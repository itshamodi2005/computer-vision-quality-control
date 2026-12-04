import unittest
import io
import tempfile
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from PIL import Image
from kolektor_benchmark import read_samples,compare

class KolektorTests(unittest.TestCase):
    def test_archive(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/"fixture.zip"
            with ZipFile(path,"w") as archive:
                for i in range(2):
                    for suffix,format,color in ((".jpg","JPEG",100),("_label.bmp","BMP",i*255)):
                        stream=io.BytesIO()
                        Image.new("L",(40,100),color).save(stream,format=format)
                        archive.writestr(f"kos01/Part{i}"+suffix,stream.getvalue())
            x,y,g=read_samples(path)
            self.assertEqual(len(x),2)
            self.assertEqual(y.tolist(),[0,1])
            self.assertEqual(g.tolist(),["kos01","kos01"])
            self.assertTrue(np.isfinite(x).all())
    def test_grouped_comparison(self):
        rng=np.random.default_rng(42)
        groups=np.repeat(np.arange(24),4)
        y=np.tile([0,0,0,1],24)
        x=rng.normal(size=(len(y),5))
        x[:,0]+=y*2
        result=compare(x,y,groups)
        for model in result["models"].values():
            self.assertEqual(sum(f["test_images"] for f in model["folds"]),96)
            self.assertTrue(0<=model["mean_average_precision"]<=1)
