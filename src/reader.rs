//! Reads XDMF time series written with the HDF5 storages (`Format="HDF"`). A document naming a
//! different storage, or a foreign document whose data turns out to be `"XML"`/`"Binary"`, is
//! rejected as [`Error::Unsupported`].
//!
//! [`TimeSeriesReader::new`] parses the whole document once, up front, so every later read call is
//! independent and can run in any order.
//!
//! A mesh written with [`crate::TimeSeriesWriter::write_mesh_with_submeshes`] has no points or
//! connectivity of its own -- reading it reassembles the mesh from the mesh's own coordinates and
//! each submesh's selector. Only the HDF5 storages keep enough to do this: ascii and binary write
//! each submesh a compacted copy of its own points, dropping any point no cell uses.

mod light_data;
mod selection;
mod submesh;
mod topology;

cfg_select! {
    feature = "hdf5" => {
        mod hdf5_reader;
    }
    _ => {
        /// Stand-in for the heavy-data reader when the `hdf5` feature is off: every `Format="HDF"`
        /// item errors. Only a foreign document reaches it, since [`TimeSeriesReader::new`] already
        /// rejects one that *says* an HDF5 storage wrote it.
        mod hdf5_reader {
            use std::path::Path;

            use crate::{Error, Result, Values, reader::sealed::SealedValueType};

            /// Nothing to cache when no file can be opened. Braced rather than a unit struct so
            /// `FileCache::default()` reads the same in both builds.
            #[derive(Default)]
            pub(super) struct FileCache {}

            pub(super) fn read(_: &Path, _: &str, _: &FileCache) -> Result<Values<'static>> {
                Err(no_hdf5_feature())
            }

            pub(super) fn read_exact_into<T: SealedValueType>(
                _: &Path,
                _: &str,
                _: &FileCache,
                _: &mut Vec<T>,
            ) -> Result<bool> {
                Err(no_hdf5_feature())
            }

            fn no_hdf5_feature() -> Error {
                Error::Unsupported {
                    reason: "the document holds Format=\"HDF\" data, but this build was compiled \
                             without the 'hdf5' feature"
                        .to_string(),
                }
            }
        }
    }
}

use std::{path::Path, str::FromStr};

use light_data::{Analysis, Document};
use selection::Membership;
use submesh::{
    check_membership_in_range, mesh_num_cells_from_membership, mesh_num_points_with_submeshes,
    parse_submesh_cells, read_points_with_submeshes, read_topology_with_submeshes, scatter_field,
    submesh_points_membership,
};

use crate::{
    CellType, ConnectivityIndex, Coordinate, DATA_STORAGE, DataAttribute, DataStorage, Error,
    Result, SUBMESH_CELLS, Values,
    xdmf_elements::{
        Domain,
        attribute::{self, AttributeType},
        data_item::{DataItem, NumberType},
        grid::Grid,
        topology::Topology,
    },
};

/// Metadata about one field found at a time step, sized so the caller can allocate a buffer
/// before reading the data.
#[derive(Clone, Debug)]
pub struct DataInfo {
    /// Name of the field
    pub name: String,
    /// The field's shape. `Tensor6`, `Matrix(n, m)` and `Generic` all write as `Matrix`, and the
    /// file does not say which, so those come back as [`DataAttribute::Generic`] with the real
    /// component count.
    pub attribute: DataAttribute,
    /// The element type the file holds this field as.
    pub number_type: NumberType,
    /// The element width, in bytes, the file holds this field at.
    pub precision: u8,
    /// Components per entity, the product of the dimensions past the first. What [`len`](Self::len)
    /// was sized with, so trust it over [`attribute`](Self::attribute)'s own count.
    pub components: usize,
    /// Total element count: `num_entities * components`.
    pub len: usize,
}

/// A type a [`TimeSeriesReader`] read call can fill a buffer with: `f32`, `f64`, `i32`, `i64`,
/// `u32` or `u64`, mirroring the [`Values`] variants.
///
/// Widening is allowed (`f32` file data read as `Vec<f64>`, `u32` as `Vec<u64>`); narrowing is
/// [`Error::NumberTypeMismatch`] rather than silently losing precision.
pub trait ValueType: sealed::SealedValueType {}

impl ValueType for f64 {}
impl ValueType for f32 {}
impl ValueType for i64 {}
impl ValueType for i32 {}
impl ValueType for u64 {}
impl ValueType for u32 {}

pub(crate) mod sealed {
    use super::{Error, Result, Values};

    // `Element` (and so `H5Type`) is a supertrait only where there is an HDF5 to read: it lets
    // `hdf5_reader::read_exact_into` fill a caller's buffer straight from a dataset of the same
    // type, without the intermediate `Values` array.
    cfg_select! {
        feature = "hdf5" => {
            pub trait SealedValueType: Sized + Copy + Default + crate::chunked::Element {
                fn from_values(values: Values<'static>) -> Result<Vec<Self>>;
            }
        }
        _ => {
            pub trait SealedValueType: Sized + Copy + Default {
                fn from_values(values: Values<'static>) -> Result<Vec<Self>>;
            }
        }
    }

    fn mismatch(requested: &str, found: &Values<'_>) -> Error {
        Error::NumberTypeMismatch {
            reason: format!(
                "requested {requested}, but the file holds {}",
                found.type_name()
            ),
        }
    }

    impl SealedValueType for f64 {
        fn from_values(values: Values<'static>) -> Result<Vec<Self>> {
            match values {
                Values::F64(v) => Ok(v.into_owned()),
                Values::F32(v) => Ok(v.iter().map(|&x| Self::from(x)).collect()),
                other => Err(mismatch("f64", &other)),
            }
        }
    }

    impl SealedValueType for f32 {
        fn from_values(values: Values<'static>) -> Result<Vec<Self>> {
            match values {
                Values::F32(v) => Ok(v.into_owned()),
                other => Err(mismatch("f32", &other)),
            }
        }
    }

    impl SealedValueType for i64 {
        fn from_values(values: Values<'static>) -> Result<Vec<Self>> {
            match values {
                Values::I64(v) => Ok(v.into_owned()),
                Values::I32(v) => Ok(v.iter().map(|&x| Self::from(x)).collect()),
                other => Err(mismatch("i64", &other)),
            }
        }
    }

    impl SealedValueType for i32 {
        fn from_values(values: Values<'static>) -> Result<Vec<Self>> {
            match values {
                Values::I32(v) => Ok(v.into_owned()),
                other => Err(mismatch("i32", &other)),
            }
        }
    }

    impl SealedValueType for u64 {
        fn from_values(values: Values<'static>) -> Result<Vec<Self>> {
            match values {
                Values::U64(v) => Ok(v.into_owned()),
                Values::U32(v) => Ok(v.iter().map(|&x| Self::from(x)).collect()),
                other => Err(mismatch("u64", &other)),
            }
        }
    }

    impl SealedValueType for u32 {
        fn from_values(values: Values<'static>) -> Result<Vec<Self>> {
            match values {
                Values::U32(v) => Ok(v.into_owned()),
                other => Err(mismatch("u32", &other)),
            }
        }
    }
}

/// Reads an XDMF time series: the mesh's metadata (including, for a mesh with submeshes, which
/// points and cells each one holds), and every read call against it.
///
/// The light data is parsed once, in [`new`](Self::new), so a reader shows the steps the document
/// had at that point; reopen it to pick up steps written since. A read holds its heavy-data file
/// open until the reader is dropped.
///
/// ```rust,no_run
/// use xdmf::TimeSeriesReader;
///
/// // open a file written with one of the two HDF5 storages
/// let reader = TimeSeriesReader::new("xdmf_writing.xdmf2").expect("failed to open XDMF file");
///
/// // points and topology (connectivity + cell types) are independent reads, each filling a
/// // buffer of whichever element type the caller wants it at
/// let mut points: Vec<f64> = Vec::new();
/// reader
///     .read_points(&mut points)
///     .expect("failed to read points");
///
/// let mut connectivity: Vec<u64> = Vec::new();
/// let mut cell_types = Vec::new();
/// reader
///     .read_topology(&mut connectivity, &mut cell_types)
///     .expect("failed to read topology");
///
/// // if the mesh was written with submeshes, each one's own cells (and points) can be recovered,
/// // as indices into the buffers above -- empty for a mesh with no submeshes
/// for (index, name) in reader.submesh_names().iter().enumerate() {
///     let cells = reader
///         .submesh_cells(index)
///         .expect("failed to read submesh cells");
///     println!("{name}: {} cells", cells.len());
/// }
///
/// // then read each step's data, reusing the same buffers
/// let mut point_data = Vec::new();
/// let mut cell_data = Vec::new();
/// for step in 0..reader.num_steps() {
///     reader
///         .read_point_data::<f64>(step, "point_data", &mut point_data)
///         .expect("failed to read point data");
///     reader
///         .read_cell_data::<f64>(step, "cell_data", &mut cell_data)
///         .expect("failed to read cell data");
/// }
/// ```
pub struct TimeSeriesReader {
    document: Document,
    /// How the document's grids break down, as positions rather than references, so it is built
    /// once here rather than by every read call.
    analysis: Analysis,
    num_points: usize,
    num_cells: usize,
    times: Vec<String>,
    submesh_names: Vec<String>,
    /// One membership per submesh, empty without submeshes: which mesh points/cells each submesh holds.
    points_membership: Vec<Membership>,
    cells_membership: Vec<Membership>,
}

impl std::fmt::Debug for TimeSeriesReader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TimeSeriesReader")
            .field("num_points", &self.num_points)
            .field("num_cells", &self.num_cells)
            .field("times", &self.times)
            .field("submesh_names", &self.submesh_names)
            .finish_non_exhaustive()
    }
}

impl TimeSeriesReader {
    /// Parse the light data (XML) of an XDMF file and report the mesh's metadata. No heavy data is
    /// touched, except for a mesh with submeshes, whose point and cell memberships are parsed here.
    /// A document written with a storage this reader cannot read is rejected here, not at the first
    /// call that reaches heavy data.
    pub fn new(file_name: impl AsRef<Path>) -> Result<Self> {
        Self::open(file_name.as_ref(), None)
    }

    /// Like [`new`](Self::new), but every heavy-data file the document names must resolve, after
    /// following `..` and symlinks, to a path inside `root`. A read naming any other file fails
    /// with [`Error::InvalidDocument`], or with an I/O error if the file does not exist. Use it for
    /// a document from an untrusted source, whose paths could otherwise name any file the process
    /// can read.
    pub fn new_confined(file_name: impl AsRef<Path>, root: impl AsRef<Path>) -> Result<Self> {
        Self::open(file_name.as_ref(), Some(root.as_ref()))
    }

    fn open(file_name: &Path, root: Option<&Path>) -> Result<Self> {
        let document = Document::open(file_name, root)?;
        check_readable(&document)?;

        let domain = document.domain()?;
        let analysis = Analysis::build(domain)?;

        let submesh_names = analysis.submesh_names().to_vec();
        let times = analysis.times(domain)?;

        let (num_points, num_cells, points_membership, cells_membership) = if submesh_names
            .is_empty()
        {
            let (num_points, num_cells) = mesh_size_plain(analysis.mesh_grid(0, domain)?, domain)?;
            (num_points, num_cells, Vec::new(), Vec::new())
        } else {
            let num_points =
                mesh_num_points_with_submeshes(analysis.mesh_grid(0, domain)?, domain)?;
            let points_membership = submesh_points_membership(&analysis, domain, &document)?;
            check_membership_in_range(&points_membership, num_points, "point")?;
            let cells_membership = parse_submesh_cells(&document, domain)?;

            if cells_membership.len() != submesh_names.len() {
                return Err(Error::InvalidDocument {
                    reason: format!(
                        "'{SUBMESH_CELLS}' lists {} submeshes, but the document has {}",
                        cells_membership.len(),
                        submesh_names.len()
                    ),
                });
            }

            let num_cells = mesh_num_cells_from_membership(&cells_membership);
            (num_points, num_cells, points_membership, cells_membership)
        };

        Ok(Self {
            document,
            analysis,
            num_points,
            num_cells,
            times,
            submesh_names,
            points_membership,
            cells_membership,
        })
    }

    /// Total number of points in the mesh.
    pub fn num_points(&self) -> usize {
        self.num_points
    }

    /// Total number of cells in the mesh
    pub fn num_cells(&self) -> usize {
        self.num_cells
    }

    /// Number of time steps written.
    pub fn num_steps(&self) -> usize {
        self.times.len()
    }

    /// The time of every step written so far, in write order. Empty if no step has been written.
    pub fn times(&self) -> &[String] {
        &self.times
    }

    /// The name of every submesh, in the order they were written. Empty when the mesh has no submeshes.
    pub fn submesh_names(&self) -> &[String] {
        &self.submesh_names
    }

    /// The global cell indices the submesh at `submesh` holds, in write order -- what
    /// [`write_mesh_with_submeshes`] would take as that submesh's index list. Indices are into the
    /// `cell_types`/`connectivity` buffers [`Self::read_topology`] fills. Empty (and `submesh`
    /// always out of range) for a mesh with no submeshes.
    ///
    /// [`write_mesh_with_submeshes`]: crate::TimeSeriesWriter::write_mesh_with_submeshes
    pub fn submesh_cells(&self, submesh: usize) -> Result<Vec<usize>> {
        self.cells_membership
            .get(submesh)
            .map(|membership| membership.iter().collect())
            .ok_or_else(|| self.submesh_out_of_range(submesh))
    }

    /// The global point indices the submesh at `submesh` holds, ascending -- indices into the
    /// `points` buffer [`Self::read_points`] fills. See [`Self::submesh_cells`] for the range
    /// rules.
    pub fn submesh_points(&self, submesh: usize) -> Result<Vec<usize>> {
        self.points_membership
            .get(submesh)
            .map(|membership| membership.iter().collect())
            .ok_or_else(|| self.submesh_out_of_range(submesh))
    }

    fn submesh_out_of_range(&self, submesh: usize) -> Error {
        Error::InvalidDocument {
            reason: format!(
                "submesh index {submesh} is out of range, the mesh has {} submeshes",
                self.submesh_names.len()
            ),
        }
    }

    /// Read the mesh's points into a buffer of `f32` or `f64` (see [`Coordinate`]), cleared first
    /// so its capacity is reused. Widening `f32` file data into a `Vec<f64>` is allowed; narrowing
    /// is [`Error::NumberTypeMismatch`].
    pub fn read_points<C: Coordinate>(&self, points: &mut Vec<C>) -> Result<()> {
        points.clear();

        let domain = self.document.domain()?;
        let first_grid = self.analysis.mesh_grid(0, domain)?;

        if self.submesh_names.is_empty() {
            read_points_plain(&self.document, domain, first_grid, points)
        } else {
            read_points_with_submeshes(&self.document, domain, first_grid, points)
        }
    }

    /// Read the mesh's connectivity into a buffer of `u32`, `u64`, `i32` or `i64` (see
    /// [`ConnectivityIndex`]) and its cell types, both cleared first so their capacity is reused.
    ///
    /// Unlike field data, the index type is checked against the *values*, since these are positions
    /// in the reassembled mesh rather than the file's own array. An index too large for the
    /// requested type is [`Error::IntegerOutOfRange`] whatever the file was written as.
    pub fn read_topology<I: ConnectivityIndex>(
        &self,
        connectivity: &mut Vec<I>,
        cell_types: &mut Vec<CellType>,
    ) -> Result<()> {
        connectivity.clear();
        cell_types.clear();

        let domain = self.document.domain()?;

        if self.submesh_names.is_empty() {
            return read_topology_plain(
                &self.document,
                domain,
                self.analysis.mesh_grid(0, domain)?,
                connectivity,
                cell_types,
            );
        }

        read_topology_with_submeshes(
            &self.document,
            &self.analysis,
            &self.points_membership,
            &self.cells_membership,
            connectivity,
            cell_types,
        )
    }

    /// What point data is present at `step`, so a caller can size a buffer and pick a type before
    /// calling [`Self::read_point_data`].
    pub fn point_data_info(&self, step: usize) -> Result<Vec<DataInfo>> {
        self.data_info(step, attribute::Center::Node, self.num_points)
    }

    /// What cell data is present at `step`, so a caller can size a buffer and pick a type before
    /// calling [`Self::read_cell_data`].
    pub fn cell_data_info(&self, step: usize) -> Result<Vec<DataInfo>> {
        self.data_info(step, attribute::Center::Cell, self.num_cells)
    }

    fn data_info(
        &self,
        step: usize,
        center: attribute::Center,
        num_entities: usize,
    ) -> Result<Vec<DataInfo>> {
        let grid = self.step_grid(step, 0)?;
        let attributes = grid.attributes.as_deref().unwrap_or_default();

        attributes
            .iter()
            .filter(|attribute| attribute.center == center)
            .map(|attribute| build_data_info(attribute, num_entities))
            .collect()
    }

    /// Read one named point attribute of one step into `into` (cleared first, capacity reused).
    /// `T` may widen the file's element type (see [`ValueType`]) but not narrow it;
    /// [`Self::point_data_info`] reports what it holds.
    pub fn read_point_data<T: ValueType>(
        &self,
        step: usize,
        name: &str,
        into: &mut Vec<T>,
    ) -> Result<()> {
        self.read_data(
            step,
            name,
            attribute::Center::Node,
            self.num_points,
            &self.points_membership,
            into,
        )
    }

    /// Read one named cell attribute of one step into `into` (cleared first, capacity reused).
    /// See [`Self::read_point_data`] for the widening rules.
    pub fn read_cell_data<T: ValueType>(
        &self,
        step: usize,
        name: &str,
        into: &mut Vec<T>,
    ) -> Result<()> {
        self.read_data(
            step,
            name,
            attribute::Center::Cell,
            self.num_cells,
            &self.cells_membership,
            into,
        )
    }

    fn read_data<T: ValueType>(
        &self,
        step: usize,
        name: &str,
        center: attribute::Center,
        num_entities: usize,
        membership: &[Membership],
        into: &mut Vec<T>,
    ) -> Result<()> {
        let domain = self.document.domain()?;

        if self.submesh_names.is_empty() {
            let grid = self.step_grid(step, 0)?;
            let attribute = find_attribute(grid, name, center)?;
            let item = attribute_item(attribute)?;

            // straight into the caller's buffer: a field written and read back at the same width
            // never needs an array of its own, so a loop over the steps allocates once rather
            // than once per step
            return selection::read_data_item_into(
                item,
                &self.document,
                domain,
                into,
                T::from_values,
            );
        }

        self.read_submesh_field(step, name, center, num_entities, membership, into)
    }

    /// One field's values, over the whole mesh, for a mesh with submeshes.
    ///
    /// A field with at least one ascending submesh is written once, whole, so a selection-shaped
    /// `DataItem`'s nested source *is* the whole field and is read directly. That also recovers an
    /// entity belonging to no submesh, which the per-submesh scatter below cannot.
    ///
    /// Only when every submesh got a private copy (none of them ascending) is there no global array
    /// to read, and the field is reassembled by scattering each copy back through its membership.
    /// An entity in no submesh is then genuinely not in the file.
    fn read_submesh_field<T: ValueType>(
        &self,
        step: usize,
        name: &str,
        center: attribute::Center,
        num_entities: usize,
        membership: &[Membership],
        into: &mut Vec<T>,
    ) -> Result<()> {
        let domain = self.document.domain()?;
        let mut submesh_values = Vec::with_capacity(self.submesh_names.len());

        for submesh in 0..self.submesh_names.len() {
            let grid = self.step_grid(step, submesh)?;
            let attribute = find_attribute(grid, name, center)?;
            let item = attribute_item(attribute)?;

            if item.item_type.is_some() {
                let (_selector, source) = selection::selection_parts(item)?;
                // the whole field, read like a mesh without submeshes -- straight into the
                // caller's buffer, and the reads already made for earlier submeshes are dropped
                return selection::read_data_item_into(
                    source,
                    &self.document,
                    domain,
                    into,
                    T::from_values,
                );
            }

            submesh_values.push(selection::read_data_item(item, &self.document, domain)?);
        }

        let scattered = scatter_field(num_entities, &submesh_values, membership)?;
        into.clear();
        into.extend(T::from_values(scattered)?);

        Ok(())
    }

    /// The grid for `submesh`'s (0 for a mesh with no submeshes) `step`-th time step.
    ///
    /// `step` is bounded by the steps [`Self::num_steps`] reports, not by how many grids the
    /// submesh has: a mesh whose steps were never written still has one grid per submesh, but that
    /// grid is the mesh itself and carries no `Time`.
    fn step_grid(&self, step: usize, submesh: usize) -> Result<&Grid> {
        if step >= self.times.len() {
            return Err(Error::InvalidDocument {
                reason: format!(
                    "step index {step} is out of range, {} steps were written",
                    self.times.len()
                ),
            });
        }

        self.analysis
            .step_grid(submesh, step, self.document.domain()?)
    }
}

/// Reject a document written with a storage this reader cannot read.
///
/// The `data_storage` `Information` is written with `Debug` formatting, so the HDF5 variants carry
/// their `deflate_level`; only the variant name matters. A document naming no storage, or one this
/// crate does not know, is a foreign file and is let through, its `DataItem`s checked for
/// `Format="HDF"` as they are read.
fn check_readable(document: &Document) -> Result<()> {
    let Some(name) = document
        .information(DATA_STORAGE)
        .and_then(|value| value.split_whitespace().next())
    else {
        return Ok(());
    };

    let Ok(storage) = DataStorage::from_str(name) else {
        return Ok(());
    };

    match storage {
        DataStorage::Hdf5SingleFile { .. } | DataStorage::Hdf5MultipleFiles { .. } => Ok(()),
        DataStorage::Ascii | DataStorage::AsciiInline | DataStorage::Binary => {
            Err(Error::Unsupported {
                reason: format!(
                    "the document was written with the {name} storage, which this reader cannot \
                     read -- only Hdf5SingleFile and Hdf5MultipleFiles can be"
                ),
            })
        }
    }
}

/// One reconstructed connectivity index as the type the caller asked for: the mesh position a
/// submesh's own point number maps to, which is what [`TimeSeriesReader::read_topology`] checks
/// rather than the file's own array. A submesh's numbering always fits; its place in the mesh may
/// not.
fn to_connectivity_index<I: ConnectivityIndex>(index: usize) -> Result<I> {
    I::from_index(index).ok_or_else(|| Error::IntegerOutOfRange {
        value: index as i128,
        reason: format!(
            "the connectivity index does not fit the requested index type, whose largest is {}",
            I::MAX_INDEX
        ),
    })
}

fn attribute_item(attribute: &attribute::Attribute) -> Result<&DataItem> {
    attribute
        .data_items
        .first()
        .ok_or_else(|| Error::InvalidDocument {
            reason: format!("Attribute '{}' has no DataItem", attribute.name),
        })
}

fn find_attribute<'a>(
    grid: &'a Grid,
    name: &str,
    center: attribute::Center,
) -> Result<&'a attribute::Attribute> {
    grid.attributes
        .as_deref()
        .unwrap_or_default()
        .iter()
        .find(|attribute| attribute.name == name && attribute.center == center)
        .ok_or_else(|| Error::InvalidDocument {
            reason: format!("no {center:?}-centered attribute named '{name}' at this step"),
        })
}

fn build_data_info(attribute: &attribute::Attribute, num_entities: usize) -> Result<DataInfo> {
    let item = attribute_item(attribute)?;

    let dims = item
        .dimensions
        .as_ref()
        .ok_or_else(|| Error::InvalidDocument {
            reason: format!("Attribute '{}' DataItem has no Dimensions", attribute.name),
        })?;
    let component_shape = dims.0.get(1..).ok_or_else(|| Error::InvalidDocument {
        reason: format!(
            "Attribute '{}' DataItem has empty Dimensions",
            attribute.name
        ),
    })?;

    let number_type = item.number_type.ok_or_else(|| Error::InvalidDocument {
        reason: format!("Attribute '{}' DataItem has no NumberType", attribute.name),
    })?;
    let precision = item.precision.ok_or_else(|| Error::InvalidDocument {
        reason: format!("Attribute '{}' DataItem has no Precision", attribute.name),
    })?;

    let components: usize = component_shape.iter().product();
    let len = num_entities
        .checked_mul(components)
        .ok_or(Error::Internal("DataInfo length does not fit a usize"))?;

    Ok(DataInfo {
        name: attribute.name.clone(),
        attribute: reconstruct_data_attribute(attribute.attribute_type, component_shape),
        number_type,
        precision,
        components,
        len,
    })
}

/// The inverse of `From<DataAttribute> for AttributeType`, lossy for `Matrix`, which `Tensor6`,
/// `Matrix(n, m)` and `Generic` all collapse onto in the file -- see [`DataInfo::attribute`].
fn reconstruct_data_attribute(
    attribute_type: AttributeType,
    component_shape: &[usize],
) -> DataAttribute {
    match attribute_type {
        AttributeType::Scalar => DataAttribute::Scalar,
        AttributeType::Vector => DataAttribute::Vector,
        AttributeType::Tensor => DataAttribute::Tensor,
        AttributeType::Tensor6 => DataAttribute::Tensor6,
        AttributeType::Matrix => {
            DataAttribute::Generic(component_shape.first().copied().unwrap_or(1))
        }
    }
}

/// Points for a mesh with no submeshes: a plain, non-selection `DataItem`.
fn read_points_plain<C: Coordinate>(
    document: &Document,
    domain: &Domain,
    grid: &Grid,
    points: &mut Vec<C>,
) -> Result<()> {
    let geometry = grid
        .geometry
        .as_ref()
        .ok_or_else(|| Error::InvalidDocument {
            reason: format!("Grid '{}' has no Geometry", grid.name),
        })?;
    let points_item = geometry
        .data_items
        .first()
        .ok_or_else(|| Error::InvalidDocument {
            reason: format!("Geometry of Grid '{}' has no DataItem", grid.name),
        })?;

    selection::read_data_item_into(
        points_item,
        document,
        domain,
        points,
        C::coordinates_from_values,
    )
}

/// Topology for a mesh with no submeshes: a plain, non-selection `DataItem`.
///
/// The file's array is read into the caller's buffer and decoded there, so a mesh whose cells
/// share one type costs exactly the one allocation the caller asked for.
fn read_topology_plain<I: ConnectivityIndex>(
    document: &Document,
    domain: &Domain,
    grid: &Grid,
    connectivity: &mut Vec<I>,
    cell_types: &mut Vec<CellType>,
) -> Result<()> {
    let topology = grid_topology(grid)?;

    selection::read_data_item_into(
        &topology.data_item,
        document,
        domain,
        connectivity,
        I::indices_from_values,
    )?;

    topology::decode_in_place(topology, connectivity, cell_types)
}

/// A grid's `Topology`, which every grid this reader looks at has.
fn grid_topology(grid: &Grid) -> Result<&Topology> {
    grid.topology
        .as_ref()
        .ok_or_else(|| Error::InvalidDocument {
            reason: format!("Grid '{}' has no Topology", grid.name),
        })
}

/// Total mesh size for a mesh with no submeshes: `num_points` from the Geometry's own resolved
/// `DataItem`, `num_cells` from the `Topology`'s `NumberOfElements`. Both are XML metadata, so no
/// heavy data is touched.
fn mesh_size_plain(grid: &Grid, domain: &Domain) -> Result<(usize, usize)> {
    let geometry = grid
        .geometry
        .as_ref()
        .ok_or_else(|| Error::InvalidDocument {
            reason: format!("Grid '{}' has no Geometry", grid.name),
        })?;
    let item = geometry
        .data_items
        .first()
        .ok_or_else(|| Error::InvalidDocument {
            reason: format!("Geometry of Grid '{}' has no DataItem", grid.name),
        })?;
    // the geometry's own DataItem is a `Reference="XML"` to the actual, named coordinate array --
    // resolve it to reach its Dimensions
    let item = light_data::resolve_reference(item, domain)?;
    let dims = item
        .dimensions
        .as_ref()
        .ok_or_else(|| Error::InvalidDocument {
            reason: format!(
                "Geometry DataItem of Grid '{}' has no Dimensions",
                grid.name
            ),
        })?;
    let num_points = *dims.0.first().ok_or_else(|| Error::InvalidDocument {
        reason: format!(
            "Geometry DataItem of Grid '{}' has empty Dimensions",
            grid.name
        ),
    })?;

    let topology = grid
        .topology
        .as_ref()
        .ok_or_else(|| Error::InvalidDocument {
            reason: format!("Grid '{}' has no Topology", grid.name),
        })?;
    let num_cells = topology
        .number_of_elements
        .parse::<usize>()
        .map_err(|_source| Error::InvalidDocument {
            reason: format!(
                "Topology NumberOfElements '{}' of Grid '{}' is not a valid number",
                topology.number_of_elements, grid.name
            ),
        })?;

    Ok((num_points, num_cells))
}
