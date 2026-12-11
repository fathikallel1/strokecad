#!/usr/bin/env python
"""Writes the synthetic phantom as a DICOM examination (ZIP) for import tests: one diffusion series holding b0 and
b1000 volumes, an ADC series and a FLAIR series. Fictitious patient."""
import argparse, os, shutil, sys, time
import numpy as np, SimpleITK as sitk
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_phantom


def write_series(img, folder, uid, desc, number, extra=None, b=None, start=0, study_uid="1.2.826.0.1.3680043.2.1125.1", tags_extra=None):
    os.makedirs(folder, exist_ok=True)
    img = sitk.Cast(sitk.RescaleIntensity(img, 0, 4000), sitk.sitkInt16)
    w = sitk.ImageFileWriter(); w.KeepOriginalImageUIDOn()
    d = img.GetDirection()
    for z in range(img.GetDepth()):
        sl = img[:, :, z]
        tags = {"0010|0010": "FANTOME^DICOM", "0010|0020": "DEMO-DCM", "0010|0030": "19600101", "0010|0040": "F",
                "0008|0020": "20261102", "0008|0060": "MR", "0008|0070": "Fantome", "0008|1090": "Synthetique",
                "0018|0087": "3", "0020|000d": study_uid, "0020|000e": uid, "0008|103e": desc, "0020|0011": str(number),
                "0020|0013": str(start + z + 1), "0008|0008": "ORIGINAL\\PRIMARY\\" + (extra or "OTHER"),
                "0020|0037": "\\".join(map(str, (d[0], d[3], d[6], d[1], d[4], d[7]))),
                "0020|0032": "\\".join(map(str, img.TransformIndexToPhysicalPoint((0, 0, z)))),
                "0028|0030": f"{img.GetSpacing()[1]}\\{img.GetSpacing()[0]}", "0018|0050": str(img.GetSpacing()[2])}
        if b is not None:
            tags["0018|9087"] = str(b)
        tags.update(tags_extra or {})
        for k, v in tags.items():
            sl.SetMetaData(k, v)
        w.SetFileName(os.path.join(folder, f"{desc.replace(' ', '_')}_{b}_{start + z:03d}.dcm")); w.Execute(sl)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    tmp = a.out + "_tmp"; ph = make_phantom.make(os.path.join(tmp, "nii"), seed=5, side="G")
    dwi = sitk.ReadImage(os.path.join(ph, "dwi.nii.gz")); adc = sitk.ReadImage(os.path.join(ph, "adc.nii.gz"))
    flair = sitk.ReadImage(os.path.join(ph, "flair.nii.gz"))
    b0 = sitk.Cast(sitk.GetImageFromArray(np.clip(sitk.GetArrayFromImage(dwi) * 0 + sitk.GetArrayFromImage(flair) * 1.3, 0, None)), sitk.sitkFloat32); b0.CopyInformation(dwi)
    base = os.path.join(tmp, "dcm")
    write_series(b0, os.path.join(base, "s1"), "1.2.3.4.100", "ep2d_diff_b0_1000 TRACE", 3, "DIFFUSION\\TRACEW", b=0)
    write_series(dwi, os.path.join(base, "s1"), "1.2.3.4.100", "ep2d_diff_b0_1000 TRACE", 3, "DIFFUSION\\TRACEW", b=1000, start=100)
    write_series(adc, os.path.join(base, "s2"), "1.2.3.4.101", "ep2d_diff_b0_1000_ADC", 4, "DIFFUSION\\ADC")
    write_series(flair, os.path.join(base, "s3"), "1.2.3.4.102", "t2_tirm_tra_dark-fluid FLAIR", 5)
    shutil.make_archive(a.out, "zip", base)
    shutil.copy(os.path.join(ph, "mask.nii.gz"), a.out + "_mask.nii.gz")
    shutil.rmtree(tmp)
    print(a.out + ".zip")


if __name__ == "__main__":
    main()
