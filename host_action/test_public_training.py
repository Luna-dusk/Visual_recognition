import unittest
from pathlib import Path

import numpy as np

from action_baseline import FEATURES, windows_for_segment
from rgb_classification import prepare_rgb, source_date, split_for_date
from train_public_fall import window_label


class PublicDataTests(unittest.TestCase):
    def test_export_date_parser_does_not_use_sequence_number(self):
        path = Path('stand_250523011212_00020_rgb.mp4')
        self.assertEqual(source_date(path), '250523')
        self.assertEqual(split_for_date('250712'), 'val')
        self.assertEqual(split_for_date('250619'), 'test')
        self.assertEqual(split_for_date('250523'), 'train')

    def test_normal_lying_transition_is_never_labelled_a_fall(self):
        self.assertEqual(window_label('adl', [.5,1.5], .3,1.8), 0)
        self.assertEqual(window_label('fall', [.5,1.5], .3,1.8), 1)
        self.assertEqual(window_label('fall', [.5,1.5], 1.6,3.1), 0)

    def test_short_fall_window_preserves_time_and_missingness_checks(self):
        times = np.arange(16)*.1
        features = np.zeros((16,FEATURES),np.float32)
        features[:,55] = 1
        windows = windows_for_segment(times,features,0,1.5,window_steps=16)
        self.assertEqual(len(windows),1)
        self.assertEqual(windows[0][1].shape,(16,56))
        features[:6,55] = 0
        self.assertFalse(windows_for_segment(times,features,0,1.5,window_steps=16))
        self.assertFalse(windows_for_segment(times,features,0,1.4,window_steps=16))

    def test_rgb_padding_retains_the_full_frame_and_masks_overlays(self):
        image = np.zeros((240,320,3),np.uint8)
        image[100:140,0] = 100
        image[100:140,-1] = 100
        image[:10] = 255
        original = image.copy()
        prepared = prepare_rgb(image)
        self.assertEqual(prepared.shape,(320,320,3))
        self.assertTrue((prepared[140:180,0]>0).all())
        self.assertTrue((prepared[140:180,-1]>0).all())
        self.assertTrue((prepared[:52]==0).all())
        np.testing.assert_array_equal(image,original)


if __name__ == '__main__':
    unittest.main()
