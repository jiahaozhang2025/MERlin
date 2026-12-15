from abc import abstractmethod
from typing import List
import pandas
import numpy as np

from merlin.core import dataset
from merlin.util import compactbarcodes, thresholdcache

try:
    from merlin.util import _barcode_rows
except ImportError:
    _barcode_rows = None


class BarcodeDB:

    """
    An abstract class for storing and retrieving barcode information.

    For each barcode in the database, the following information is stored:
        barcode - the error corrected binary word corresponding to the barcode
        assigned_barcode -
        barcode_id - the index of the barcode in the codebook
        fov - the field of view where the barcode was identified
        mean_intensity - the mean intensity in the pixels corresponding to
            this  barcode
        max_intensity - the max intensity in the pixels corresponding to
            this barcode
        area - the number of pixels covered by the barcode
        mean_distance - the distance between the barcode and the measured
            pixel traces averaged for all pixels corresponding to the barcode
        min_distance - the minimum distance between the barcode and the measured
            pixel traces of all pixels corresponding to the barcode
        x,y,z - the average x,y,z position of all pixels covered by the barcode
        weighted_x, weighted_y, weighted_z - the average x,y,z position of
            of all pixels covered by the barcode weighted by the magnitude
            of each pixel
        global_x, global_y, global_z - the global x,y,z position of the barcode
        cell_index - the cell that contains this barcode
        intensity_i - the mean intensity across corresponding pixels for
            bit i where i is an integer from 0 to the number of bits-1.
    """

    def __init__(self, dataSet, analysisTask):
        self._dataSet = dataSet
        self._analysisTask = analysisTask
        try:
            self._codebook = self._analysisTask.get_codebook()
        except AttributeError:
            self._codebook = self._dataSet.get_codebook()
            
    def _get_bc_column_types(self):
        columnInformation = {'barcode_id': np.uint16,
                             'fov': np.uint16,
                             'mean_intensity': np.float32,
                             'max_intensity': np.float32,
                             'area': np.uint16,
                             'mean_distance': np.float32,
                             'min_distance': np.float32,
                             'x': np.float32,
                             'y': np.float32,
                             'z': np.float32,
                             'global_x': np.float32,
                             'global_y': np.float32,
                             'global_z': np.float32,
                             'cell_index': np.int32}

        for i in range(self._codebook.get_bit_count()):
            columnInformation['intensity_'+str(i)] = np.float32

        return columnInformation

    @abstractmethod
    def empty_database(self, fov: int=None) -> None:
        """Remove all barcodes from this database.

        Args:
            fov: index of the field of view. If specified, only barcodes
                corresponding to the specified fov will be removed. Otherwise,
                all barcodes will be removed.
        """
        pass

    @abstractmethod
    def get_barcodes(self, fov: int=None, columnList: List[str]=None,
                     chunksize: int=None):
        """Get barcodes stored in this database.

        Args:
            fov: index of the field view. If None, barcodes for all fovs
                are returned.
            columnList: list of columns to extract. If not specified, all
                columns are returned.
            chunksize: the size of chunks to iterate. If not specified, a
                pandas dataframe is returned otherwise an iterator over the
                barcodes is returned.
        Returns:
            if chunksize is not set, a pandas dataframe containing all the
                requested barcodes is returned. Otherwise an iterator is
                returned that iterates over the requested barcodes.
        """
        pass

    @abstractmethod
    def get_filtered_barcodes(
            self, areaThreshold: int, intensityThreshold: float,
            distanceThreshold: float=None, fov: int=None, chunksize: int=None):
        """Get barcodes from this barcode database that pass the area and
        intensity thresholds.

        Args:
            areaThreshold: the minimum area threshold. Barcodes that
                have an area equal to the specified threshold are included
                in the output.
            intensityThreshold: the minimum value for mean_intenity for
                the select barcodes
            distanceThreshold: the maximum value for min_distance for
                the select barcodes
            fov: index of the field view. If None, barcodes for all fovs
                are returned.
            chunksize: the size of chunks to iterate. If not specified, a
                pandas dataframe is returned otherwise an iterator over the
                barcodes is returned.
        Returns:
            if chunksize is not set, a pandas dataframe containing all the
                requested barcodes is returned. Otherwise an iterator is
                returned that iterates over the requested barcodes.
        """
        pass

    @abstractmethod
    def get_intensities_for_barcodes_with_area(
            self, area: int) -> pandas.Series:
        """Gets the barcode intensities for barcodes that have the specified
        area.
        """
        pass

    @abstractmethod
    def write_barcodes(self, barcodeInformation: pandas.DataFrame,
                       fov: int=None) -> None:
        """Writes the specified barcodes into the barcode database.

        If all the barcodes correspond to the same fov, then fov can be
        specified to improve performance. This function does not verify that
        fov is specified incorrectly. If fov is specified but the provided
        barcodes are not all from the same fov, the barcode database may become
        corrupted.

        Args:
            barcodeInformation: barcodes to write to the database. The
                dataframe must have the columns specified for a barcode
                database.
            fov: the fov of the barcodes if they all correspond to the same
                fov. If barcodeInformation contains barcodes from different
                fovs, then fov should be set to None.
        """
        pass

    def get_barcode_intensities(self) -> pandas.Series:
        """Get mean intensities for all barcodes in this database.

        Returns:
            series containing mean intensity for all barcodes
        """
        return self.get_barcodes(
                columnList=['mean_intensity'])['mean_intensity']

    def get_barcode_areas(self) -> pandas.Series:
        """Get areas for all barcodes in this database.

        Returns:
            series containing areas for all barcodes
        """
        return self.get_barcodes(columnList=['area'])['area']

    def get_barcode_distances(self) -> pandas.Series:
        """Get mean distances, which require full barcode summaries.

        Filter summaries only store min_distance. Read that column explicitly
        when the distance used for filtering is wanted.

        Returns:
            series containing distances for all barcodes
        """
        return self.get_barcodes(columnList=['mean_distance'])['mean_distance']


def _numeric_barcodes(frame, types):
    """Only stream dense numeric columns with the usual integer row labels."""
    if (frame.index.dtype != np.int64 or not frame.columns.is_unique
            or isinstance(frame.columns, pandas.MultiIndex)):
        return False
    for name, dtype in frame.dtypes.items():
        if (not isinstance(name, str) or not isinstance(dtype, np.dtype)
                or dtype.kind not in 'iuf'):
            return False
        # Let pandas validate potentially missing or non-finite integer
        # values before appending any rows.
        if dtype.kind == 'f' and np.dtype(types.get(name, dtype)).kind in 'iu':
            return False
    return True


def _numeric_blocks(table):
    """Map ordinary pandas numeric table blocks to their column names."""
    dtype = table.dtype
    if 'index' not in dtype.names or dtype['index'] != np.int64:
        return None
    groups = []
    seen = []
    for field in dtype.names:
        if field == 'index':
            continue
        names = getattr(table.attrs, field + '_kind', None)
        if (not field.startswith('values_block_') or not isinstance(names, (list, tuple))
                or dtype[field].shape != (len(names),)):
            return None
        storage = dtype[field].base
        if storage.kind not in 'iuf':
            return None
        seen.extend(names)
        groups.append((field, names, storage))
    if len(seen) != len(set(seen)):
        return None
    return groups


def _record_layout(table, frame, types):
    """Match actual HDF5 block names and column order, including on resume."""
    groups = _numeric_blocks(table)
    if groups is None or sum(len(names) for _, names, _ in groups) != len(frame.columns):
        return None
    for _, names, storage in groups:
        for name in names:
            if name not in frame or storage != types.get(name, frame[name].dtype):
                return None
    return groups


def _can_pack_rows(dtype, layout):
    """Only use the native interleaver for an exact, packed field layout."""
    if _barcode_rows is None or len(layout) != 3:
        return False
    floats, ids, small = layout
    expected = np.dtype([('index', np.int64),
                         (floats[0], np.float32, (len(floats[1]),)),
                         (ids[0], np.int32, (2,)),
                         (small[0], np.uint16, (3,))])
    return dtype == expected


def _append_batched(store, frame, types):
    """Write ordinary pandas table records using bounded packing buffers."""
    # Pandas creates or checks the schema and stores the original index
    # values. index=False skips building an auxiliary search index on new
    # tables. No existing PyTables index is removed.
    first = min(4096, len(frame))
    store.append('barcodes', frame.iloc[:first].astype(types),
                 format='table', index=False, expectedrows=len(frame))
    if first == len(frame):
        return

    table = store.get_storer('barcodes').table
    layout = _record_layout(table, frame, types)
    if layout is None:
        # A pandas version or user table may use a different layout. Only
        # append the remaining rows. Never retry a partially failed write.
        store.append('barcodes', frame.iloc[first:].astype(types),
                     format='table', index=False)
        return

    block = 8192
    records = np.empty(block, dtype=table.dtype)
    columns = [(field, [frame[name].to_numpy(copy=False) for name in names],
                np.empty((len(names), block), dtype=dtype))
               for field, names, dtype in layout]
    native = _can_pack_rows(table.dtype, layout)
    buffers = [scratch for _, _, scratch in columns]
    for start in range(first, len(frame), block):
        stop = min(start + block, len(frame))
        batch = records[:stop - start]
        index = frame.index[start:stop].to_numpy(copy=False)
        for field, sources, scratch in columns:
            # Convert contiguous slices, then transpose one small block
            # into the interleaved PyTables rows.
            for row, source in zip(scratch, sources):
                row[:len(batch)] = source[start:stop]
        if native:
            _barcode_rows.pack(batch.view(np.uint8).reshape(len(batch), -1),
                               np.ascontiguousarray(index), *buffers)
        else:
            batch['index'] = index
            for field, _, scratch in columns:
                batch[field] = scratch[:, :len(batch)].T
        table.append(batch)
    table.flush()


class PyTablesBarcodeDB(BarcodeDB):

    def __init__(self, dataSet: dataset.DataSet, analysisTask):
        super().__init__(dataSet, analysisTask)

    def _threshold_source(self, fov):
        params = getattr(self._analysisTask, 'parameters', None) or {}
        if (params.get('write_threshold_cache', False)
                and hasattr(self._dataSet, '_analysis_result_save_path')):
            return self._dataSet._analysis_result_save_path(
                'barcode_data', self._analysisTask, fov, 'barcodes', '.h5')

    def _coordinate_transform(self, fov):
        """Propose the simple stage transform. The writer verifies each axis."""
        try:
            x, y = self._dataSet.get_fov_offset(fov)
            scale = self._dataSet.get_microns_per_pixel()
            transform = np.asarray([scale, x, y], dtype=np.float32)
        except (AttributeError, KeyError, IndexError, TypeError, ValueError,
                NotImplementedError):
            return None
        if transform.shape == (3,) and np.all(np.isfinite(transform)):
            return transform

    def empty_database(self, fov: int=None) -> None:
        if fov is None:
            for f in self._dataSet.get_fovs():
                self.empty_database(f)

        self._dataSet.delete_pandas_hdfstore(
            'barcode_data', self._analysisTask, fov, 'barcodes')
        source = self._threshold_source(fov)
        if source is not None:
            thresholdcache.discard(source)

    def get_barcodes(self, fov=None, columnList=None, chunkSize=None)\
            -> pandas.DataFrame:

        if fov is None:
            barcodes = pandas.concat(
                [self.get_barcodes(fov=x, columnList=columnList)
                 for x in self._dataSet.get_fovs()], sort=False)
        else:
            try:
                with self._dataSet.open_pandas_hdfstore(
                        'r', 'barcode_data', self._analysisTask,
                        fov, 'barcodes') as pandasHDF:

                    if compactbarcodes.ROOT in pandasHDF:
                        table = compactbarcodes.CompactTable(pandasHDF)
                        return table.frame(columnList)
                    if 'barcodes' not in pandasHDF:
                        return pandas.DataFrame()

                    if columnList is None:
                        barcodes = pandasHDF['barcodes']
                    else:
                        barcodes = pandas.read_hdf(pandasHDF, key='barcodes',
                                                   columns=columnList)

            except OSError:
                barcodes = pandas.DataFrame()

        # if no barcodes are present make sure the dataframe still has the
        # correct columns
        if len(barcodes) == 0:
            if columnList:
                barcodes = pandas.DataFrame(columns=columnList)
            else:
                columns = self._get_bc_column_types()
                params = getattr(self._analysisTask, 'parameters', None) or {}
                if params.get('barcode_write_backend') in ('compact', 'packed'):
                    # unique_id is supplied by Decode rather than cast by the
                    # database, but it is also part of an empty Decode result.
                    columns = {'unique_id': np.int32, **columns}
                    if params.get('barcode_summary', 'filter') == 'filter':
                        for name in compactbarcodes.EXTRA_SUMMARIES:
                            columns.pop(name, None)
                    if not params.get('extract_intensity_traces', False):
                        columns = [c for c in columns if not c.startswith('intensity_')]
                barcodes = pandas.DataFrame(columns=columns)

        return barcodes

    def iter_barcode_columns(self, fov, columns, chunk_size=131072):
        """Yield numeric column arrays in row order, without the row index.

        HDF5 table records interleave intensity traces with the few fields
        needed for thresholding. Read a bounded block and detach only the
        requested columns. Let pandas interpret other layouts.
        """
        if chunk_size <= 0:
            raise ValueError('chunk_size must be positive')
        columns = list(columns)
        try:
            store = self._dataSet.open_pandas_hdfstore(
                'r', 'barcode_data', self._analysisTask, fov, 'barcodes')
        except FileNotFoundError:
            return  # A completed, empty decode can have no file.
        with store:
            compact = compactbarcodes.ROOT in store
            if not compact and 'barcodes' not in store:
                return
            storer = None if compact else store.get_storer('barcodes')
            if storer is not None and not storer.is_table:
                start = 0
                while True:
                    part = store.select('barcodes', start=start, stop=start + chunk_size)
                    if part.empty:
                        break
                    yield {c: part[c].to_numpy(copy=True) for c in columns}
                    start += len(part)
                return
            table = compactbarcodes.CompactTable(store) if compact else storer.table
            offset = 0
            source = self._threshold_source(fov)
            if source is not None:
                for records in thresholdcache.blocks(
                        source, table.nrows, columns, chunk_size):
                    offset += len(records)
                    yield {c: records[c].copy() for c in columns}
                if offset == table.nrows:
                    return
            if compact:
                yield from table.blocks(columns, chunk_size, start=offset)
                return
            layout = _numeric_blocks(table)
            positions = {name: (field, i)
                         for field, names, _ in (layout or [])
                         for i, name in enumerate(names)}
            direct = all(c in positions for c in columns)
            for start in range(offset, table.nrows, chunk_size):
                stop = min(start + chunk_size, table.nrows)
                if direct:
                    block = table.read(start, stop)
                    result = {c: block[positions[c][0]][:, positions[c][1]].copy()
                              for c in columns}
                    del block
                else:
                    part = store.select('barcodes', start=start, stop=stop, columns=columns)
                    result = {c: part[c].to_numpy(copy=True) for c in columns}
                yield result

    def get_selected_barcodes(self, fov, columns, select, chunk_size=16384):
        """Filter native numeric records before materializing a DataFrame.

        select receives the requested arrays and returns one boolean per row.
        Return None for layouts that need the caller's pandas implementation.
        Preserve original column order and row labels, including duplicates.
        """
        if chunk_size <= 0:
            raise ValueError('chunk_size must be positive')
        try:
            store = self._dataSet.open_pandas_hdfstore(
                'r', 'barcode_data', self._analysisTask, fov, 'barcodes')
        except FileNotFoundError:
            return None
        with store:
            if compactbarcodes.ROOT in store:
                table = compactbarcodes.CompactTable(store)
                if not columns or not all(c in table.columns for c in columns):
                    return None
                return table.selected(columns, select, chunk_size)
            if 'barcodes' not in store:
                return None
            storer = store.get_storer('barcodes')
            if not storer.is_table:
                return None
            table = storer.table
            # Let pandas interpret axis metadata and verify the physical
            # dtypes before treating any of the table blocks as numeric.
            sample = store.select('barcodes', start=0, stop=1)
            if not _numeric_barcodes(sample, {}):
                return None
            layout = _record_layout(table, sample, {})
            if layout is None or not all(c in sample for c in columns):
                return None
            positions = {name: (field, i) for field, names, _ in layout
                         for i, name in enumerate(names)}
            inputs = [positions[c] for c in columns]
            kept = []
            buffer = np.empty(min(chunk_size, table.nrows), dtype=table.dtype)
            for start in range(0, table.nrows, chunk_size):
                stop = min(start + chunk_size, table.nrows)
                block = buffer[:stop - start]
                table.read(start, stop, out=block)
                mask = np.asarray(select(*(block[field][:, i] for field, i in inputs)))
                if mask.dtype != np.bool_ or mask.shape != (len(block),):
                    raise ValueError('select must return one boolean per row')
                if np.any(mask):
                    kept.append(block[mask])
        if not kept:
            return sample.iloc[:0]
        rows = np.concatenate(kept)
        data = {name: rows[field][:, i] for name, (field, i) in positions.items()}
        index = pandas.Index(rows['index'], name=sample.index.name)
        return pandas.DataFrame(data, index=index, columns=sample.columns, copy=False)

    def get_filtered_barcodes(
            self, areaThreshold: int, intensityThreshold: float,
            distanceThreshold: float=None, fov: int=None, chunksize: int=None):
        allBarcodes = self.get_barcodes(fov)
        if distanceThreshold is None:
            filteredBarcodes = allBarcodes[
                (allBarcodes['area'] >= areaThreshold)
                & (allBarcodes['mean_intensity'] >= intensityThreshold)]
        else:
            filteredBarcodes = allBarcodes[
                (allBarcodes['area'] >= areaThreshold)
                & (allBarcodes['mean_intensity'] >= intensityThreshold)
                & (allBarcodes['min_distance'] <= distanceThreshold)]

        return filteredBarcodes

    def get_intensities_for_barcodes_with_area(
            self, area: int) -> pandas.Series:
        allBarcodes = self.get_barcodes(columnList=['area', 'mean_intensity'])
        return allBarcodes[allBarcodes['area'] == area]['mean_intensity']

    def write_barcodes(self, barcodeInformation: pandas.DataFrame,
                       fov: int=None, *, batch_with_index: bool=False,
                       deferred_xy=None) -> None:
        if len(barcodeInformation) <= 0:
            return

        if fov is None:
            if deferred_xy is not None:
                raise ValueError('Deferred coordinates require a single FOV')
            for f in barcodeInformation.fov.unique():
                self.write_barcodes(
                        barcodeInformation.loc[barcodeInformation['fov'] == f],
                        fov=f, batch_with_index=batch_with_index)
            # Without this the per-fov slices are written and then the whole
            # frame is appended again to a fov=None store. Unreachable today --
            # all nine call sites in this fork pass fov explicitly -- but the
            # branch is wrong as written.
            return

        # Compression settings only affect newly created tables.
        parameters = getattr(self._analysisTask, 'parameters', None) or {}
        backend = parameters.get('barcode_write_backend', 'pandas')
        if backend not in ('pandas', 'batched', 'compact', 'packed'):
            raise ValueError('barcode_write_backend must be pandas, batched, compact or packed')
        # A task can opt into packing batches while retaining its usual
        # pandas search index. An explicit writer choice always wins.
        batch_with_index = batch_with_index and 'barcode_write_backend' not in parameters
        use_batches = batch_with_index or backend != 'pandas'
        source = self._threshold_source(fov)
        if source is not None:
            previous = thresholdcache.stamp(source)

        complib = parameters.get('barcode_complib', 'blosc:lz4')
        level = int(parameters.get('barcode_complevel', 5) or 0)
        with self._dataSet.open_pandas_hdfstore(
                'a', 'barcode_data', self._analysisTask, fov, 'barcodes',
                complib=complib, complevel=level) as pandasHDF:
            # Resume the physical layout already on disk, even if a saved
            # task was reloaded with different writer defaults.
            compact = (compactbarcodes.ROOT in pandasHDF or
                       (backend in ('compact', 'packed') and 'barcodes' not in pandasHDF))
            if deferred_xy is not None and not compact:
                raise ValueError('Deferred coordinates require compact storage')
            tablesType = self._get_bc_column_types()
            # Downstream tasks may write the selected rows in pandas format.
            # Preserve the reduced schema instead of restoring NaN placeholders.
            reduced = compactbarcodes.EXTRA_SUMMARIES.isdisjoint(barcodeInformation)
            missingColumns = [
                column for column in tablesType
                if column not in barcodeInformation.columns
                and not column.startswith('intensity_')
                and not (reduced and column in compactbarcodes.EXTRA_SUMMARIES)
                and not (deferred_xy is not None and column in ('global_x', 'global_y'))
            ]
            if missingColumns or not use_batches:
                barcodeInformation = barcodeInformation.copy()
            for column in missingColumns:
                barcodeInformation[column] = np.nan

            presentType = {column: dtype for column, dtype
                           in tablesType.items()
                           if column in barcodeInformation.columns}

            if compact:
                if not _numeric_barcodes(barcodeInformation, presentType):
                    raise ValueError('Compact barcodes require numeric columns '
                                     'and an int64 index')
                transform = (self._coordinate_transform(fov) if deferred_xy is None
                             else np.asarray(deferred_xy, dtype=np.float32))
                total = compactbarcodes.append(
                    pandasHDF, barcodeInformation, presentType, complib, level,
                    packed=backend == 'packed',
                    summary=parameters.get('barcode_summary', 'filter'),
                    transform=transform, deferred=deferred_xy is not None)
            elif use_batches and _numeric_barcodes(barcodeInformation, presentType):
                _append_batched(pandasHDF, barcodeInformation, presentType)
                if batch_with_index:
                    pandasHDF.create_table_index('barcodes', columns=['index'])
            else:
                pandasHDF.append(
                    'barcodes',
                    barcodeInformation.astype(presentType),
                    format='table')
            if source is not None and not compact:
                total = pandasHDF.get_storer('barcodes').nrows

        if source is not None:
            thresholdcache.append(source, previous, total, barcodeInformation)
