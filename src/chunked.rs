//! A 1D dataset's shuffle + deflate chunks, filtered on every core and moved through HDF5 as the
//! bytes it stores: HDF5 runs its own filter pipeline on one thread, which dominates the time of a
//! large compressed read or write.

use std::{
    io::{self, Read, Write},
    num::NonZero,
    path::Path,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
};

use flate2::{Compression, read::ZlibDecoder, write::ZlibEncoder};
use hdf5::{Dataset, H5Type, filters::Filter};

use crate::{Error, Result, error::io_ctx};

/// Chunks a dataset needs before sharing them out pays for the stored bytes this holds besides
/// the caller's array, which HDF5 would have kept to itself.
pub(crate) const MIN_CHUNKS: usize = 4;

/// Compressed chunks that may wait for the file for each thread of [`write()`], or for each thread
/// of [`read_into`] to inflate them.
const CHUNKS_AHEAD: usize = 2;

/// Threads to share `chunks` chunks out to, started for one call and gone after it.
///
/// Not a thread pool such as rayon's: its threads do not survive a `fork()` (Python's
/// `multiprocessing`), which leaves the child waiting forever, and a caller waiting on it from one
/// of its threads may be handed another of its own tasks, which deadlocks on a lock it holds.
fn thread_count(chunks: usize) -> usize {
    thread::available_parallelism()
        .map_or(1, NonZero::get)
        .min(chunks)
}

/// Filter-mask bits of a chunk stored without the shuffle (first in the pipeline) or the deflate.
const SKIP_SHUFFLE: u32 = 1;
const SKIP_DEFLATE: u32 = 2;

/// An element type of the datasets this module filters, converted to and from native-endian bytes.
pub trait Element: H5Type + Copy + Default + Send + Sync {
    /// Writes this element's native-endian bytes into `bytes`, which is its size long.
    fn put(self, bytes: &mut [u8]);

    /// The element whose native-endian bytes are `bytes`, which is its size long.
    fn get(bytes: &[u8]) -> Self;
}

macro_rules! impl_element {
    ($($t:ty),*) => {$(
        impl Element for $t {
            fn put(self, bytes: &mut [u8]) {
                bytes.copy_from_slice(&self.to_ne_bytes());
            }

            fn get(bytes: &[u8]) -> Self {
                let mut array = [0; size_of::<$t>()];
                array.copy_from_slice(bytes);
                Self::from_ne_bytes(array)
            }
        }
    )*};
}

impl_element!(f64, f32, i64, i32, u64, u32);

/// Writes `data` into the new 1D `dataset`, chunked by `chunk` elements and filtered by shuffle
/// then deflate at `level`, as HDF5 would have stored it. Meant for [`MIN_CHUNKS`] chunks or more.
pub(crate) fn write<T: Element>(
    dataset: &Dataset,
    data: &[T],
    chunk: usize,
    level: u8,
) -> Result<()> {
    let threads = thread_count(data.len().div_ceil(chunk));

    // thread `n` compresses every `threads`th chunk from the `n`th on, and this one writes them in
    // file order by taking from each in turn
    thread::scope(|scope| {
        let shares: Vec<_> = (0..threads)
            .map(|first| {
                let (sender, receiver) = mpsc::sync_channel(CHUNKS_AHEAD);
                let compress_share = move || {
                    let mut shuffled = vec![0; chunk * size_of::<T>()];
                    for values in data.chunks(chunk).skip(first).step_by(threads) {
                        // the receiver is gone once a write failed
                        if sender.send(compress(values, &mut shuffled, level)).is_err() {
                            break;
                        }
                    }
                };
                // where no thread starts, the share is compressed below, as its sender is dropped
                drop(thread::Builder::new().spawn_scoped(scope, compress_share));
                receiver
            })
            .collect();

        for ((index, values), share) in data.chunks(chunk).enumerate().zip(shares.iter().cycle()) {
            let compressed = share
                .recv()
                .unwrap_or_else(|_| compress(values, &mut vec![0; chunk * size_of::<T>()], level));
            let bytes = compressed.map_err(|source| {
                io_ctx("deflating a dataset chunk", Path::new(&dataset.filename()))(source)
            })?;
            dataset
                .write_chunk(&[index * chunk], 0, &bytes)
                .map_err(|source| Error::Hdf5 {
                    operation: "writing a dataset chunk",
                    source,
                })?;
        }

        Ok(())
    })
}

/// Fills `into` with the whole 1D `dataset` if it holds `T` and is stored as [`MIN_CHUNKS`] or
/// more shuffle + deflate chunks, reporting whether it did; on `false` the caller reads it through
/// HDF5, which also reports any error met here.
pub(crate) fn read_into<T: Element>(dataset: &Dataset, into: &mut [T]) -> bool {
    let Some(&[chunk]) = dataset.chunk().as_deref() else {
        return false;
    };
    // `is` compares byte order too, which the native-endian conversion relies on
    if !dataset.dtype().is_ok_and(|dtype| dtype.is::<T>())
        || !matches!(
            dataset.filters().as_slice(),
            [Filter::Shuffle, Filter::Deflate(_)]
        )
        || into.len().div_ceil(chunk) < MIN_CHUNKS
    {
        return false;
    }

    let threads = thread_count(into.len().div_ceil(chunk));
    let failed = AtomicBool::new(false);
    let inflate = |(bytes, mask): (Vec<u8>, u32), plain: &mut [u8], values: &mut [T]| {
        if !decompress(&bytes, mask, plain, values) {
            failed.store(true, Ordering::Relaxed);
        }
    };

    // the mirror of `write`: this thread reads the chunks in file order, and thread `n` inflates
    // every `threads`th from the `n`th on. HDF5 is only called here, as its lock may already be
    // this thread's
    thread::scope(|scope| {
        let shares: Vec<_> = (0..threads)
            .map(|_| {
                let (sender, receiver) =
                    mpsc::sync_channel::<((Vec<u8>, u32), &mut [T])>(CHUNKS_AHEAD);
                let inflate_share = move || {
                    let mut plain = vec![0; chunk * size_of::<T>()];
                    for (stored, values) in receiver {
                        inflate(stored, &mut plain, values);
                    }
                };
                // where no thread starts, the share is inflated below, as its receiver is dropped
                drop(thread::Builder::new().spawn_scoped(scope, inflate_share));
                sender
            })
            .collect();

        for ((index, values), share) in into
            .chunks_mut(chunk)
            .enumerate()
            .zip(shares.iter().cycle())
        {
            if failed.load(Ordering::Relaxed) {
                break;
            }
            let Ok(stored) = dataset.read_chunk(&[index * chunk]) else {
                failed.store(true, Ordering::Relaxed);
                break;
            };
            if let Err(mpsc::SendError((stored, values))) = share.send((stored, values)) {
                inflate(stored, &mut vec![0; chunk * size_of::<T>()], values);
            }
        }
    });

    !failed.into_inner()
}

/// One chunk's stored bytes: `values` shuffled into byte planes in `shuffled`, a whole chunk's
/// worth, padded with zeros (the default fill value) as HDF5 stores a partial last chunk, then
/// deflated.
fn compress<T: Element>(values: &[T], shuffled: &mut [u8], level: u8) -> io::Result<Vec<u8>> {
    let chunk = shuffled.len() / size_of::<T>();
    if values.len() < chunk {
        shuffled.fill(0);
    }
    let mut element = [0; 8];
    let element = &mut element[..size_of::<T>()];
    for (index, value) in values.iter().enumerate() {
        value.put(element);
        for (plane, byte) in element.iter().enumerate() {
            shuffled[plane * chunk + index] = *byte;
        }
    }

    let mut encoder = ZlibEncoder::new(
        Vec::with_capacity(shuffled.len() / 2),
        Compression::new(level.into()),
    );
    encoder.write_all(shuffled)?;
    encoder.finish()
}

/// The inverse of [`compress`] into `values` (fewer than a chunk for a partial last chunk), by
/// way of `plain`, a whole chunk's unfiltered bytes; skips the filters `mask` says the chunk
/// skipped. `false` for a stream that does not inflate to exactly a whole chunk, or a filter this
/// module does not know.
fn decompress<T: Element>(bytes: &[u8], mask: u32, plain: &mut [u8], values: &mut [T]) -> bool {
    let plain = match mask & !SKIP_SHUFFLE {
        0 => {
            let mut decoder = ZlibDecoder::new(bytes);
            let complete = decoder.read_exact(plain).is_ok()
                && decoder.read(&mut [0]).is_ok_and(|read| read == 0);
            if !complete {
                return false;
            }
            &*plain
        }
        SKIP_DEFLATE if bytes.len() == plain.len() => bytes,
        _ => return false,
    };

    let chunk = plain.len() / size_of::<T>();
    if mask & SKIP_SHUFFLE == 0 {
        let mut element = [0; 8];
        let element = &mut element[..size_of::<T>()];
        for (index, value) in values.iter_mut().enumerate() {
            for (plane, byte) in element.iter_mut().enumerate() {
                *byte = plain[plane * chunk + index];
            }
            *value = T::get(element);
        }
    } else {
        for (value, element) in values.iter_mut().zip(plain.chunks_exact(size_of::<T>())) {
            *value = T::get(element);
        }
    }

    true
}

#[cfg(test)]
mod tests {
    use std::{
        sync::Mutex,
        time::{Duration, Instant},
    };

    use approx::assert_relative_eq;
    use hdf5::File as H5File;
    use rayon::prelude::*;
    use temp_dir::TempDir;

    use super::*;

    fn dataset<T: H5Type>(file: &H5File, name: &str, len: usize, chunk: usize) -> Dataset {
        file.new_dataset::<T>()
            .shuffle()
            .deflate(3)
            .chunk(chunk)
            .shape(len)
            .create(name)
            .unwrap()
    }

    #[test]
    fn written_chunks_read_back_through_hdf5() {
        let tmp_dir = TempDir::new().unwrap();
        let file = H5File::create(tmp_dir.path().join("chunks.h5")).unwrap();

        // a partial last chunk, more chunks than the threads hold, and chunks of a single element
        for (len, chunk) in [(10, 2), (3001, 3), (5, 1)] {
            let floats: Vec<f64> = (0..len).map(|i| (i as f64).sin()).collect();
            let ints: Vec<i32> = (0..len).map(|i| i as i32 - 7).collect();

            let ds = dataset::<f64>(&file, &format!("f64_{len}"), len, chunk);
            write(&ds, &floats, chunk, 3).unwrap();
            assert_relative_eq!(ds.read_raw::<f64>().unwrap().as_slice(), floats.as_slice());

            let ds = dataset::<i32>(&file, &format!("i32_{len}"), len, chunk);
            write(&ds, &ints, chunk, 3).unwrap();
            assert_eq!(ds.read_raw::<i32>().unwrap(), ints);
        }
    }

    #[test]
    fn chunks_written_by_hdf5_read_back_here() {
        let tmp_dir = TempDir::new().unwrap();
        let file = H5File::create(tmp_dir.path().join("chunks.h5")).unwrap();

        for (len, chunk) in [(10, 2), (200, 3)] {
            let data: Vec<u64> = (0..len as u64).map(|i| i * 0x0101_0101).collect();
            let ds = dataset::<u64>(&file, &format!("u64_{len}"), len, chunk);
            ds.write(&data).unwrap();

            let mut read = vec![0; len];
            assert!(read_into(&ds, &mut read));
            assert_eq!(read, data);
        }
    }

    #[test]
    fn chunks_skipping_a_filter_read_back_here() {
        let tmp_dir = TempDir::new().unwrap();
        let path = tmp_dir.path().join("chunks.h5");
        let file = H5File::create(&path).unwrap();
        let ds = dataset::<u32>(&file, "u32", 8, 2);

        let plain =
            |values: [u32; 2]| -> Vec<u8> { values.iter().flat_map(|v| v.to_ne_bytes()).collect() };
        let shuffled = |values: [u32; 2]| {
            let mut inflated = Vec::new();
            ZlibDecoder::new(compress(&values, &mut [0; 8], 3).unwrap().as_slice())
                .read_to_end(&mut inflated)
                .unwrap();
            inflated
        };
        let deflated = |bytes: Vec<u8>| {
            let mut encoder = ZlibEncoder::new(Vec::new(), Compression::new(3));
            encoder.write_all(&bytes).unwrap();
            encoder.finish().unwrap()
        };

        ds.write_chunk(&[0], 0, &compress(&[1_u32, 2], &mut [0; 8], 3).unwrap())
            .unwrap();
        ds.write_chunk(&[2], SKIP_DEFLATE, &shuffled([3, 4]))
            .unwrap();
        ds.write_chunk(&[4], SKIP_SHUFFLE, &deflated(plain([5, 6])))
            .unwrap();
        ds.write_chunk(&[6], SKIP_SHUFFLE | SKIP_DEFLATE, &plain([7, 8]))
            .unwrap();

        // HDF5 can report a stale mask for the chunk written last until the file is reopened
        drop((ds, file));
        let ds = H5File::open(&path).unwrap().dataset("u32").unwrap();

        let mut read = vec![0; 8];
        assert!(read_into(&ds, &mut read));
        assert_eq!(read, ds.read_raw::<u32>().unwrap());
        assert_eq!(read, [1, 2, 3, 4, 5, 6, 7, 8]);
    }

    #[test]
    fn other_layouts_are_left_to_hdf5() {
        let tmp_dir = TempDir::new().unwrap();
        let file = H5File::create(tmp_dir.path().join("chunks.h5")).unwrap();
        let mut read = vec![0.0; 8];
        let chunk = 8 / MIN_CHUNKS;

        let contiguous = file
            .new_dataset::<f64>()
            .shape(8)
            .create("contiguous")
            .unwrap();
        assert!(!read_into(&contiguous, &mut read));

        let deflate_only = file
            .new_dataset::<f64>()
            .deflate(3)
            .chunk(chunk)
            .shape(8)
            .create("deflate_only")
            .unwrap();
        assert!(!read_into(&deflate_only, &mut read));

        let too_few = dataset::<f64>(&file, "too_few", 8, chunk + 1);
        assert!(!read_into(&too_few, &mut read));

        // an unwritten chunk is HDF5's to fill
        let unwritten = dataset::<f64>(&file, "unwritten", 8, chunk);
        assert!(!read_into(&unwritten, &mut read));

        let corrupt = dataset::<f64>(&file, "corrupt", 8, chunk);
        for offset in (0..8).step_by(chunk) {
            corrupt.write_chunk(&[offset], 0, &[1, 2, 3]).unwrap();
        }
        assert!(!read_into(&corrupt, &mut read));
    }

    #[test]
    fn a_failing_write_returns_its_error() {
        let tmp_dir = TempDir::new().unwrap();
        let file = H5File::create(tmp_dir.path().join("chunks.h5")).unwrap();
        let ds = dataset::<f64>(&file, "f64", 8, 2);

        // threads still compressing the chunks past the dataset's end must not hold it up
        std::assert_matches!(
            write(&ds, &vec![1.0; 10_000], 2, 3).unwrap_err(),
            Error::Hdf5 { operation, .. } if operation == "writing a dataset chunk"
        );
    }

    /// Runs `test` on a thread of its own, so that a deadlock fails the test rather than hanging it.
    fn assert_finishes(test: impl FnOnce() + Send + 'static) {
        let (sender, receiver) = mpsc::channel();
        thread::spawn(move || {
            test();
            sender.send(()).unwrap();
        });

        receiver.recv_timeout(Duration::from_secs(120)).unwrap();
    }

    /// Fails if [`write()`] waits on the pool its caller runs on: the waiting thread then takes up
    /// another of these tasks, and with it the lock it already holds.
    #[test]
    fn rayon_tasks_sharing_a_lock_can_write() {
        assert_finishes(|| {
            let tmp_dir = TempDir::new().unwrap();
            let data: Vec<f64> = (0..4_000).map(f64::from).collect();
            for round in 0..150 {
                let path = tmp_dir.path().join(format!("{round}.h5"));
                let file = Mutex::new(H5File::create(path).unwrap());
                (0..2 + round % 20).into_par_iter().for_each(|task| {
                    let file = file.lock().unwrap();
                    let ds = dataset::<f64>(&file, &task.to_string(), data.len(), 100);
                    write(&ds, &data, 100, 3).unwrap();
                });
            }
        });
    }

    /// The same for [`read_into`].
    #[test]
    fn rayon_tasks_sharing_a_lock_can_read() {
        assert_finishes(|| {
            let tmp_dir = TempDir::new().unwrap();
            let file = H5File::create(tmp_dir.path().join("chunks.h5")).unwrap();
            let data: Vec<f64> = (0..40_000).map(f64::from).collect();
            let ds = dataset::<f64>(&file, "f64", data.len(), 1000);
            write(&ds, &data, 1000, 3).unwrap();

            let read = Mutex::new(vec![0.0; data.len()]);
            for round in 0..150 {
                (0..2 + round % 20).into_par_iter().for_each(|_| {
                    assert!(read_into(&ds, &mut read.lock().unwrap()));
                });
            }
        });
    }

    /// Fails if another thread than the caller's calls HDF5, whose lock the caller holds.
    #[test]
    fn a_caller_holding_the_hdf5_lock_can_write_and_read() {
        assert_finishes(|| {
            let tmp_dir = TempDir::new().unwrap();
            let file = H5File::create(tmp_dir.path().join("chunks.h5")).unwrap();
            let data: Vec<f64> = (0..1000).map(f64::from).collect();
            let ds = dataset::<f64>(&file, "f64", data.len(), 10);
            let mut read = vec![0.0; data.len()];

            hdf5::sync::sync(|| {
                write(&ds, &data, 10, 3).unwrap();
                assert!(read_into(&ds, &mut read));
            });

            assert_relative_eq!(read.as_slice(), data.as_slice());
        });
    }

    /// Fails if finding a chunk scans those before it, which took over 100 times as long as HDF5's
    /// own read here; a tenth of that is still far above what small chunks cost.
    #[test]
    fn reading_many_chunks_is_not_quadratic() {
        let tmp_dir = TempDir::new().unwrap();
        let file = H5File::create(tmp_dir.path().join("chunks.h5")).unwrap();
        let data: Vec<f64> = (0..60_000).map(f64::from).collect();
        let ds = dataset::<f64>(&file, "f64", data.len(), 2);
        write(&ds, &data, 2, 3).unwrap();
        let mut read = vec![0.0; data.len()];

        let start = Instant::now();
        ds.read_into_raw(&mut read).unwrap();
        let by_hdf5 = start.elapsed();

        let start = Instant::now();
        assert!(read_into(&ds, &mut read));
        let here = start.elapsed();

        assert!(here < 20 * by_hdf5, "{here:?} here, {by_hdf5:?} by HDF5");
    }
}
