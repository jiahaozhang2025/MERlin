import csv,json,sys,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pandas as pd
from merlin.util.stitched import workflow,configure,registration_review
from merlin.analysis import stitched

OPERATORS=Path(workflow.__file__).parent/'operators'
sys.path.insert(0,str(OPERATORS))
import acquisition
# A made-up acquisition; operator modules read the geometry when imported.
GEOMETRY=acquisition.use(dict(microns_per_pixel=.108,frame_px=2048,fovs=range(4),anchor_fov=1,z_um=(.5,60.)))
from tile_layout import owner_for_global_xy,MPP
from full_decode_operators import own_components,DecodeHaloTooSmall
from full_filter_operators import deduplicate_identity,fit_streaming_threshold
from merlin.util import barcodefilters
from merlin.analysis import filterbarcodes
from merlin.util.stitched.cell_centers import map_fragments


class StitchedTests(unittest.TestCase):
    def metadata(self,folder,index=1):
        folder.mkdir(exist_ok=True)
        (folder/f'codebook_{index}_test.csv').write_text('name,id,A,B,C,D\nGene1,a,1,1,0,0\nGene2,b,0,0,1,1\nBlank1,c,1,0,1,0\n')
        (folder/'dataorganization.csv').write_text('readoutName,imagingRound\nA,10\nB,11\nC,12\nD,12\n')
        (folder/'positions.csv').write_text('0,0\n200,0\n0,200\n200,200\n')
        return SimpleNamespace(analysisPath=str(folder),rawDataPath=str(folder/'raw'))

    def test_requested_codebook_and_dependency_graph(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds=self.metadata(Path(tmp));config=dict(anchor_fov=1,codebook_index=1,metadata_dir=tmp)
            c=workflow.configuration(ds,{'configuration':config})
            self.assertEqual(c['rounds'],[0,10,11,12]);self.assertEqual(c['codeword_count'],3);self.assertEqual(c['fov_count'],4)
            pipeline=configure.make_pipeline(config,partition=True,report=True)
            tasks={}
            ds.load_analysis_task=lambda name:tasks[name]
            for entry in pipeline['analysis_tasks']:
                cls=getattr(stitched,entry['task']);t=cls(ds,entry['parameters'],entry['analysis_name']);tasks[t.analysisName]=t
                self.assertTrue(set(t.get_dependencies()).issubset(tasks))
            self.assertEqual(tasks['StitchedExtract'].fragment_count(),16)
            self.assertEqual(tasks['StitchedPartitionJoin'].fragment_count(),4)
            self.assertEqual(tasks['StitchedDecode'].fragment_count(),32)
            self.assertEqual(tasks['StitchedDeduplicate'].fragment_count(),3)
            self.assertEqual(tasks['StitchedCalibrationImages'].fragment_count(),62)
            self.assertIn('StitchedReview',tasks['StitchedCalibrationPlan'].get_dependencies())
            self.assertIn('StitchedPartitionVerify',tasks['StitchedCellCenters'].get_dependencies())
            self.assertIn('StitchedCellCenters',tasks['StitchedAnalysis'].get_dependencies())
            with self.assertRaises(ValueError):workflow.configuration(ds,{'configuration':dict(config,codebook_index=0)})
            for bad in [dict(config,anchor_fov=None),dict(config,anchor_fov=4),{k:v for k,v in config.items() if k!='anchor_fov'}]:
                with self.assertRaises(ValueError):workflow.configuration(ds,{'configuration':bad})
            good=dict(config,search_offsets_um={'0':{'2':[1.,-2.,0]}},mask_archive=tmp,mask_first_plane_um=.5,mask_plane_step_um=1.,partition_seed=3)
            self.assertEqual(workflow.configuration(ds,{'configuration':good})['search_offsets_um'],{'0':{'2':[1.,-2.,0]}})
            for bad in [dict(good,search_offsets_um={'0':{'4':[0,0,0]}}),dict(good,search_offsets_um={'0':{'1':[0,0]}}),
                        dict(good,mask_plane_step_um=None),dict(good,mask_plane_step_um=0),dict(good,partition_seed=1.5)]:
                with self.assertRaises(ValueError):workflow.configuration(ds,{'configuration':bad})

    def test_submicron_boundary_unique_owner(self):
        layout={'origin_pixel_xy':[0,0],'shape_tiles_yx':[1,2]}
        x=np.array([[2048*MPP-1e-5,4],[2048*MPP,4],[2048*MPP+1e-5,4]])
        np.testing.assert_array_equal(owner_for_global_xy(x,layout),[0,1,1])

    def test_truncated_component_is_not_silently_counted(self):
        labels=np.zeros((12,12),int);labels[1:6,4:7]=1
        frame=pd.DataFrame(dict(unique_id=[1],global_x=[.5],global_y=[.5],x=[4.],y=[4.]))
        with self.assertRaises(DecodeHaloTooSmall):
            own_components(frame,labels,{'shape_yx':[8,8],'tile_id':0},{'origin_pixel_xy':[0,0],'shape_tiles_yx':[1,1]},2,0)

    def test_cross_tile_cross_z_dedup_is_global(self):
        frame=pd.DataFrame(dict(barcode_uid=['a','b','c'],barcode_id=[0,0,0],global_x=np.array([2047.8,2048.2,3000])*MPP,
            global_y=[4.,4.,4.],z=[0,1,1],mean_intensity=[10.,20.,15.],output_tile=[0,1,1]))
        kept,removed=deduplicate_identity(frame,[1.,2.],barcodefilters.remove_zplane_duplicates_single_barcodeid,MPP)
        self.assertEqual(set(kept.barcode_uid),{'b','c'});self.assertEqual(set(removed.barcode_uid),{'a'})
        pd.testing.assert_frame_equal(kept,frame.loc[[1,2]])

    def test_neighbor_center_recovers_own_outside_support(self):
        offsets={'own':{'0':{'t':[2000,0],'how':'test'},'1':{'t':[0,0],'how':'test'}},'pairs':{'1_0':{'t':[0,0],'how':'test'}}}
        setup={'offsets':offsets,'crops':{'0':[0,0],'1':[0,0]},
               'mask_layout':dict(downsample=2,first_plane_um=1.,plane_step_um=1.,last_plane_um=59.)}
        cells=pd.DataFrame(dict(stack=[0],label=[1],cell_uid=[7],cx_ds=[100],cy_ds=[100],cz_ds=[40],nvox=[10]))
        out=map_fragments(cells,{'models':{'0':{},'1':{}}},setup,lambda p,f,m:p+np.array([f*10,0,0]))
        self.assertEqual(out.reference_fov.iloc[0],1);self.assertTrue(out.used_neighbor.iloc[0]);self.assertEqual(out.cell_uid.iloc[0],7)
        self.assertAlmostEqual(out.global_x.iloc[0],200*MPP+10)

    def test_geometry_is_measured_not_assumed(self):
        self.assertEqual(GEOMETRY.last_px,2047);self.assertAlmostEqual(GEOMETRY.width_um,2048*.108)
        self.assertEqual(acquisition.depth_bins(6),[(i*10.,(i+1)*10.) for i in range(6)])
        for bad in [dict(fovs=[0,2]),dict(anchor_fov=7),dict(z_um=(5.,5.))]:
            with self.assertRaises(ValueError):acquisition.Geometry(**dict(GEOMETRY.as_dict(),**bad))
        from partition_masks import mask_layout
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp)/'segmentation/masks').mkdir(parents=True)
            np.savez_compressed(Path(tmp)/'segmentation/masks/masks_00.npz',masks=np.zeros((3,512,512),np.uint32))
            layout=mask_layout(tmp,dict(mask_first_plane_um=2.,mask_plane_step_um=.5))
            self.assertEqual((layout['planes'],layout['downsample'],layout['last_plane_um']),(3,4,3.))
            with self.assertRaises(ValueError):mask_layout(tmp,{})

    def test_global_map_inverse_jacobian_and_anchor(self):
        import global_quadratic as gq
        rng=np.random.default_rng(3);model=dict(normalization=dict(center_xyz_um=[110.,110.,30.],scale_xyz_um=[100.,100.,20.]),models={})
        for fov in GEOMETRY.fovs:
            beta=rng.normal(0,.035,(7,3));beta[0]=rng.normal(0,1.,3)
            if fov==GEOMETRY.anchor_fov:beta[:]=0.
            model['models'][str(fov)]=dict(stage_origin_xyz_um=[fov*200.,0.,0.],coefficients_7x3_um=beta.tolist())
        points=rng.uniform([0,0,0],[GEOMETRY.width_um]*2+[60.],(500,3))
        for fov in GEOMETRY.fovs:
            np.testing.assert_allclose(gq.inverse_global(gq.apply_global(points,fov,model),fov,model),points,atol=1e-6)
            numerical=np.stack([(gq.apply_global(points+np.eye(3)[d]*1e-4,fov,model)-gq.apply_global(points-np.eye(3)[d]*1e-4,fov,model))/2e-4 for d in range(3)],axis=-1)
            np.testing.assert_allclose(gq.jacobian(points,fov,model),numerical,atol=1e-7)
        anchor=GEOMETRY.anchor_fov
        np.testing.assert_allclose(gq.apply_global(points,anchor,model),points+[anchor*200.,0.,0.])

    def test_qa_does_not_treat_sparse_or_ambiguous_as_success(self):
        good=dict(status='IDENTIFIABLE',xy_residual_px=.5,z_residual_um=.2)
        self.assertFalse(registration_review.metrics([good]*7)['qualified_gates_pass'])
        self.assertTrue(registration_review.metrics([good]*8)['qualified_gates_pass'])
        self.assertFalse(registration_review.metrics([dict(status='AMBIGUOUS_IMAGE_MATCH')]*100)['qualified_gates_pass'])

    def test_optimizer_preserves_absolute_intensity_scale(self):
        from merlin.analysis.optimize import OptimizeIteration
        from fresh_pipeline.fresh_optimize import canonical_aggregate
        scales,bg,_=canonical_aggregate(OptimizeIteration,np.array([50.,100.]),np.zeros(2),
            [np.array([1.,1.]),np.array([1.,1.])],[np.zeros(2),np.zeros(2)])
        np.testing.assert_array_equal(scales,[50.,100.])
        np.testing.assert_array_equal(bg,[0.,0.])

    def test_cluster_resources_cover_optimizer_workers(self):
        p=configure.make_pipeline(dict(num_threads=2,optimizer_workers=4,anchor_fov=0))
        r=configure.cluster_resources(p)
        self.assertEqual(r['StitchedOptimize']['cpus'],8)
        self.assertEqual(r['StitchedDecode']['cpus'],2)
        self.assertEqual(r['StitchedDecodeDone']['cpus'],1)

    def test_current_canonical_streaming_adaptive_uses_real_blank_counts(self):
        book=SimpleNamespace(get_blank_indexes=lambda:[2],get_coding_indexes=lambda:[0,1],get_barcode_count=lambda:3)
        frame=pd.DataFrame([dict(barcode_id=i%2,mean_intensity=10.,min_distance=.1,area=7) for i in range(1000)]+
            [dict(barcode_id=2,mean_intensity=.5,min_distance=.6,area=30) for _ in range(50)])
        task,result=fit_streaming_threshold(lambda:iter([frame.iloc[:517],frame.iloc[517:]]),book,filterbarcodes)
        self.assertEqual(result['raw_barcodes'],1050);self.assertEqual(result['raw_blank_barcodes'],50)
        self.assertTrue(result['histogram_count_conservation_passed']);self.assertTrue(np.isfinite(result['blank_fraction_threshold']))

if __name__=='__main__':unittest.main()
