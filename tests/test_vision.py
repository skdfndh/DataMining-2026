"""Run with python -m unittest discover -s tests. No weights or real images needed."""
import unittest
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import torch

from task1_clustering.main import evaluate as cluster_metrics
from task2_anomaly.main import ROOT, calibrate, distances, evaluate, select_method, split


class ImageTasksTest(unittest.TestCase):
    def test_unmatched_clusters_are_still_counted(self):
        result = cluster_metrics(['a', 'a', 'b'], [0, 1, 2])
        self.assertEqual(np.sum(result['counts']), 3)
        self.assertEqual(sorted(result['cluster_ids']), [0, 1, 2])
        self.assertAlmostEqual(result['accuracy'], 2 / 3)

    def test_calibration_rejects_unusable_data(self):
        for labels, scores in [([0, 0], [1, 2]), ([0, 1], [1, np.nan]), ([0, 1], [1])]:
            with self.assertRaises(ValueError):
                calibrate(labels, scores)

    def test_cluster_ids_are_arbitrary(self):
        result = cluster_metrics(['a', 'a', 'b', 'b'], [1, 1, 0, 0])
        self.assertEqual(result['accuracy'], 1)
        self.assertEqual(result['cluster_ids'], [1, 0])
        self.assertEqual(result['counts'], [[2, 0], [0, 2]])

    def test_one_to_one_matching(self):
        result = cluster_metrics(['a', 'a', 'a', 'b'], [0, 0, 1, 1])
        self.assertEqual(result['accuracy'], 0.75)

    def test_split_uses_no_label_file(self):
        with ZipFile(BytesIO(), 'w') as archive:
            for group, n in [('train/good', 200), ('train/bad', 50), ('test', 55)]:
                for i in range(n):
                    archive.writestr(f'{ROOT}/hazelnut/{group}/{i}.png', b'')
            archive.writestr('__MACOSX/._1.png', b'')
            fit, val, y, test = split(archive, 'hazelnut')
            self.assertEqual(fit, split(archive, 'hazelnut')[0])
            self.assertEqual(len(set(fit + val + test)), 305)
            self.assertEqual(len(fit), 160)
            self.assertTrue(all('/good/' in n for n in fit))
            np.testing.assert_array_equal(y, ['/bad/' in n for n in val])

    def test_nearest_distance(self):
        query = torch.tensor([[0., 1.], [-1., 0.]])
        bank = torch.eye(2)
        torch.testing.assert_close(distances(query, bank), torch.cdist(query, bank).amin(1))

    def test_calibration_and_selection(self):
        y = np.array([0, 1, 0, 1])
        scores = np.array([[0, 1], [1, 4], [2, 2], [3, 3]])
        best, cuts = select_method(y, scores)
        self.assertEqual(best, 1)
        self.assertEqual(cuts, [(2.5, 0.75), (2.5, 1.)])
        self.assertEqual(select_method(y, scores[:, [1, 1]])[0], 0)
        cut, ba = calibrate(y, np.ones(4, dtype=np.float32))
        self.assertGreater(cut, 1)
        self.assertEqual(ba, 0.5)

    def test_threshold_inclusive(self):
        result = evaluate([0, 1, 1], np.array([0.1, 0.2, 0.3]), 0.2)
        self.assertEqual(result['confusion'], [[1, 0], [0, 2]])
        self.assertEqual(result['f1'], 1)


if __name__ == '__main__':
    unittest.main()
