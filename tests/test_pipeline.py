"""Quick checks that need no photos or trained weights (runs in a few seconds).

    python -m unittest discover -s tests

These test geometry, loss and matching logic on tiny synthetic examples.
They say nothing about model accuracy; evaluate/evaluate_cascade.py does that.
"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image
import torch

from lilycascade.crops import crop_to_photo, heatmap_to_points, prepare_crop
from lilycascade.tip_model import TipUNet, find_peaks
from lilycascade.training import match_points, sparse_loss, valid_heatmap


class PipelineTests(unittest.TestCase):
    def test_class_masks_and_reviewed_negatives(self):
        logits=torch.zeros(1,2,8,8,requires_grad=True)
        sparse_loss(logits,torch.zeros_like(logits),torch.tensor([[1.,0.]]),[100,100]).backward()
        self.assertGreater(logits.grad[0,0].abs().sum().item(),0)
        self.assertEqual(logits.grad[0,1].abs().sum().item(),0)
        logits=torch.zeros(1,2,8,8,requires_grad=True)
        sparse_loss(logits,torch.zeros_like(logits),torch.ones(1,2),[100,100]).backward()
        self.assertGreater(logits.grad[0,1].sum().item(),0)

    def test_padding_and_one_to_one_matching(self):
        image=np.zeros((32,32),dtype=np.float32);image[0,0]=1;image[16,16]=.9
        masked=valid_heatmap(image,{'padding_xy':[0,4],'resized_wh':[32,24]})
        peaks=find_peaks(masked,.8,4)
        self.assertEqual(len(peaks),1)
        self.assertEqual(match_points(peaks,[[16,16]],6)[:3],(1,0,0))
        self.assertEqual(match_points(peaks,[],6)[:3],(0,1,0))

    def test_model_output_and_size(self):
        torch.set_num_threads(1)
        small=TipUNet(8);large=TipUNet(16)
        self.assertLess(sum(p.numel() for p in small.parameters()),sum(p.numel() for p in large.parameters()))
        with torch.inference_mode():output=small(torch.zeros(1,3,32,32))
        self.assertEqual(tuple(output.shape),(1,2,32,32))
        self.assertTrue(torch.isfinite(output).all())

    def test_builder_geometry_preservation_background_and_missing_review(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);base=root/'base';base.mkdir();records=[]
            xml=ET.Element('annotations')
            for split,name,kind in [('train','a.jpg','flower'),('val','b.jpg','flower'),('train','background.jpg','background')]:
                image=f'{name}.png';heatmap=f'{name}.npy'
                Image.new('RGB',(32,32),(100,0,0)).save(base/image)
                target=np.zeros((32,32),np.float32)
                if kind=='flower':target[12,12]=1
                np.save(base/heatmap,target)
                records.append({'id':name,'split':split,'kind':kind,'source_image':name,'source_sha256':name,'source_wh':[64,48],
                                'image':image,'heatmap':heatmap,'points_xy':[[12,12]] if kind=='flower' else [],
                                'source_point_indices':[0] if kind=='flower' else [],'source_points_xy':[[24,16]] if kind=='flower' else [],
                                'crop_xyxy':[0,0,64,48],'resized_wh':[32,24],'padding_xy':[0,4],'scale_xy':[.5,.5]})
                if kind=='flower':
                    entry=ET.SubElement(xml,'image',name=name,width='64',height='48')
                    ET.SubElement(entry,'points',label='anther_tip',points='24,16')
                    ET.SubElement(entry,'points',label='stigma_tip',points='32,24')
            (base/'manifest.json').write_text(json.dumps({'target_channels':['anther_tip'],'image_size':32,'sigma':2,'crop_margin':.1,'samples':records}))
            annotations=root/'annotations.xml';ET.ElementTree(xml).write(annotations)
            command=[sys.executable,str(ROOT/'data'/'add_stigma_points.py'),'--base',str(base),'--annotations',str(annotations),'--output',str(root/'merged'),'--stigma-review-complete']
            result=subprocess.run(command,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            merged=json.loads((root/'merged/manifest.json').read_text())
            for record in merged['samples']:
                target=np.load(root/'merged'/record['heatmap'])
                np.testing.assert_array_equal(target[0],np.load(base/record['heatmap']))
                self.assertEqual(record['channel_reviewed'],[True,True])
                if record['kind']=='flower':
                    self.assertEqual(record['points_xy'][1],[[16.,16.]])
                    self.assertEqual(np.unravel_index(target[1].argmax(),target[1].shape),(16,16))
                else:self.assertEqual(float(target.sum()),0.)
            xml.remove(xml.findall('image')[1]);ET.ElementTree(xml).write(annotations)
            command[command.index('--output')+1]=str(root/'must_not_exist')
            result=subprocess.run(command,capture_output=True,text=True)
            self.assertNotEqual(result.returncode,0)
            self.assertFalse((root/'must_not_exist').exists())

    def test_crop_round_trip(self):
        """A point placed in the crop must map back to the same photo pixel."""
        photo=Image.new('RGB',(400,300))
        crop,geometry=prepare_crop(photo,[100,50,300,150])
        self.assertEqual(crop.size,(256,256))
        x,y=150.0,100.0  # photo point inside the box
        sx,sy=geometry['scale_xy'];left,top=geometry['crop_xyxy'][:2];px,py=geometry['padding_xy']
        cx,cy=(x-left)*sx+px,(y-top)*sy+py
        back=crop_to_photo(cx,cy,geometry)
        self.assertAlmostEqual(back[0],x,places=6);self.assertAlmostEqual(back[1],y,places=6)
        heatmap=np.zeros((256,256),np.float32);heatmap[round(cy),round(cx)]=0.9
        points=heatmap_to_points(heatmap,geometry,0.5)
        self.assertEqual(len(points),1)
        self.assertLess(abs(points[0]['xy'][0]-x)+abs(points[0]['xy'][1]-y),2)


if __name__=='__main__':unittest.main()
