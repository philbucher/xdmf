//! A 1D dataset's shuffle + deflate chunks, filtered on every core and moved through HDF5 as the
//! bytes it stores: HDF5 runs its own filter pipeline on one thread, which dominates the time of a
//! large compressed read or write.

use std::{
    io::{self, Read, Write},
    path::Path,
};

use flate2::{Compression, read::ZlibDecoder, write::ZlibEncoder};
use hdf5::{Dataset, H5Type, filters::Filter};
use rayon::prelude::*;

use crate::{Error, Result, error::io_ctx};

/// Chunks a dataset needs before sharing them out pays for the stored bytes this holds besides
/// the caller's array, which HDF5 would have kept to itself.
pub(crate) const MIN_CHUNKS: usize = 4;

/// Chunks [`write()`] compresses while it writes the ones before them, in file order: a few per
/// thread, so threads rarely idle at a batch's end and the held compressed bytes scale with them.
fn batch_len() -> usize {
    4 * rayon::current_num_threads()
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
    // a batch is compressed while the one before it is written, so writes overlap compression
    // and the chunks still land in the file in order
    let batch_len = batch_len();
    let mut pending: Option<(usize, Vec<Vec<u8>>)> = None;
    for (batch_index, batch) in data.chunks(chunk * batch_len).enumerate() {
        let previous = pending.take();
        let (written, compressed) = rayon::join(
            || {
                previous.map_or(Ok(()), |(index, chunks)| {
                    write_batch(dataset, index * batch_len * chunk, chunk, &chunks)
                })
            },
            || {
                batch
                    .par_chunks(chunk)
                    .map_init(
                        || vec![0; chunk * size_of::<T>()],
                        |shuffled, values| compress(values, shuffled, level),
                    )
                    .collect::<io::Result<Vec<_>>>()
            },
        );
        written?;
        let compressed = compressed.map_err(|source| {
            io_ctx("deflating a dataset chunk", Path::new(&dataset.filename()))(source)
        })?;
        pending = Some((batch_index, compressed));
    }

    pending.map_or(Ok(()), |(index, chunks)| {
        write_batch(dataset, index * batch_len * chunk, chunk, &chunks)
    })
}

/// Writes [`write()`]'s compressed chunks of a batch starting at element `start`, in order.
fn write_batch(dataset: &Dataset, start: usize, chunk: usize, chunks: &[Vec<u8>]) -> Result<()> {
    for (index, bytes) in chunks.iter().enumerate() {
        dataset
            .write_chunk(&[start + index * chunk], 0, bytes)
            .map_err(|source| Error::Hdf5 {
                operation: "writing a dataset chunk",
                source,
            })?;
    }

    Ok(())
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

    // each chunk is read under HDF5's lock and inflated outside it, so reads overlap inflation
    into.par_chunks_mut(chunk)
        .enumerate()
        .try_for_each_init(
            || vec![0; chunk * size_of::<T>()],
            |plain, (index, values)| {
                let (bytes, mask) = dataset.read_chunk(&[index * chunk]).ok()?;
                decompress(&bytes, mask, plain, values).then_some(())
            },
        )
        .is_some()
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
    use approx::assert_relative_eq;
    use hdf5::File as H5File;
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

        // a partial last chunk, several batches, and chunks of a single element
        for (len, chunk) in [(10, 2), (batch_len() * 9 + 1, 3), (5, 1)] {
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
        let file = H5File::create(tmp_dir.path().join("chunks.h5")).unwrap();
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
}
