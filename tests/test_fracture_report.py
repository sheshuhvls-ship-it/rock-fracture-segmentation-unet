import unittest

import numpy as np

from fracture_analysis import fracture_measurements
from fracture_report import create_analysis_pdf


class FractureReportTests(unittest.TestCase):
    def test_report_contains_pdf_document(self):
        image = np.zeros((32, 48, 3), dtype=np.uint8)
        mask = np.zeros((32, 48), dtype=bool)
        mask[10, 4:20] = True
        overlay = image.copy()
        overlay[mask] = (255, 0, 0)
        report = create_analysis_pdf(
            image,
            mask,
            overlay,
            "rock.png",
            fracture_measurements(mask),
            "Low",
            94.2,
            "unit-test model",
        )

        self.assertTrue(report.startswith(b"%PDF-"))
        self.assertGreater(len(report), 1000)


if __name__ == "__main__":
    unittest.main()
