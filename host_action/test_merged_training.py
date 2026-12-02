"""Meaningful checks for partial supervision, balancing, and inference geometry."""
import unittest

import numpy as np
import torch

from predict_merged_actions import crop_person,trailing_window
from train_merged_rgb import sampling_weights, score
from train_merged_temporal import partial_loss


class MergedTrainingTests(unittest.TestCase):
    def test_singleton_partial_loss_equals_cross_entropy(self):
        logits=torch.tensor([[2.,0.,-1.],[0.,3.,1.]],requires_grad=True)
        target=torch.tensor([0,2]);mask=torch.nn.functional.one_hot(target,3).bool()
        self.assertTrue(torch.allclose(partial_loss(logits,mask),torch.nn.functional.cross_entropy(logits,target)))

    def test_coarse_lying_has_no_preferred_fine_posture(self):
        allowed=torch.tensor([[True,True,False]])
        first=partial_loss(torch.tensor([[4.,0.,-1.]]),allowed)
        second=partial_loss(torch.tensor([[0.,4.,-1.]]),allowed)
        self.assertTrue(torch.allclose(first,second))
        self.assertGreater(float(partial_loss(torch.tensor([[0.,0.,4.]]),allowed)),float(first))

    def test_group_balancing_prevents_long_clip_dominating(self):
        rows=[{'label':'standing','group':'a','dataset':'Real'}]*10
        rows += [{'label':'standing','group':'b','dataset':'Real'}]
        rows += [{'label':'sitting','group':'c','dataset':'Real'}]*2
        weights=sampling_weights(rows)
        self.assertAlmostEqual(sum(weights[:10]),weights[10])
        self.assertAlmostEqual(sum(weights[:11]),sum(weights[11:]))

    def test_person_crop_preserves_aspect_and_black_padding(self):
        image=np.full((100,200,3),255,np.uint8)
        crop=crop_person(image,np.array([80.,10.,100.,90.]))
        self.assertEqual(crop.shape,(320,320,3))
        self.assertEqual(int(crop[160,0].max()),0)
        self.assertEqual(int(crop[160,160].min()),255)

    def test_unsupported_test_class_is_unavailable(self):
        result=score(['standing'],['standing'],['standing','prone'])
        self.assertIsNone(result['per_class']['prone']['recall'])
        self.assertEqual(result['macro_f1_supported_classes'],1.)

    def test_stream_window_accepts_non_integer_video_frame_grid(self):
        for fps in [25.,29.89]:
            times=np.ceil(np.arange(10)*fps/10)/fps
            features=np.zeros((10,56),np.float32);features[:,55]=1
            window=trailing_window(times,features,10)
            self.assertIsNotNone(window,f'fps={fps}')
            self.assertEqual(window.shape,(10,56))

    def test_stream_window_rejects_real_gap_and_missing_poses(self):
        times=np.arange(10)/10;features=np.zeros((10,56),np.float32);features[:,55]=1
        self.assertIsNone(trailing_window(np.delete(times,4),np.delete(features,4,axis=0),10))
        features[:4,55]=0
        self.assertIsNone(trailing_window(times,features,10))


if __name__=='__main__':unittest.main()
