#!/usr/bin/env python
"""Fills a StrokeCAD instance with a fictitious demonstration patient built from the synthetic phantom.

  python tools/demo_seed.py --url http://127.0.0.1:8770 --admin-password admin
"""
import argparse, os, sys, tempfile, time
import httpx, SimpleITK as sitk
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_phantom

ap = argparse.ArgumentParser(); ap.add_argument('--url', default='http://127.0.0.1:8770'); ap.add_argument('--admin-password', default='admin'); ap.add_argument('--new-admin-password', default='admin-demo')
a = ap.parse_args()
c = httpx.Client(base_url=a.url, timeout=120)
tok = c.post('/api/auth/login', json={'username': 'admin', 'password': a.admin_password}).json()['token']
H = {'Authorization': 'Bearer ' + tok}
if c.get('/api/auth/me', headers=H).json()['must_change_password']:
    c.post('/api/auth/password', headers=H, json={'old': a.admin_password, 'new': a.new_admin_password})
c.post('/api/users', headers=H, json={'username': 'dr.demo', 'full_name': 'Dr Demo', 'role': 'medecin', 'password': 'demo-medecin'})
c.post('/api/users', headers=H, json={'username': 'manip.demo', 'full_name': 'Technician Demo', 'role': 'manipulateur', 'password': 'demo-manip'})
d = tempfile.mkdtemp()
ph = make_phantom.make(os.path.join(d, 'ph'), seed=3, side='D')
m = sitk.ReadImage(os.path.join(ph, 'mask.nii.gz')); arr = sitk.GetArrayFromImage(m)
arr[16, 118:121, 60:63] = 1; arr[9, 40:42, 96:98] = 1; arr[20, 150, 100] = 1     # typical small false positives
p = sitk.GetImageFromArray(arr); p.CopyInformation(m); sitk.WriteImage(p, os.path.join(ph, 'pred.nii.gz'))
pid = c.post('/api/patients', headers=H, json={'last_name': 'PHANTOM', 'first_name': 'Demonstration', 'cin': '00000001', 'ipp': 'DEMO-001', 'birth_date': '1958-04-12', 'sex': 'M'}).json()['id']
files = {k: (f, open(os.path.join(ph, f), 'rb')) for k, f in (('dwi', 'dwi.nii.gz'), ('adc', 'adc.nii.gz'), ('flair', 'flair.nii.gz'), ('mask', 'pred.nii.gz'))}
eid = c.post(f'/api/patients/{pid}/exams', headers=H, files=files, data={'exam_date': '2026-11-02', 'onset_hours': '3.5', 'manufacturer': 'Phantom', 'scanner': 'synthetic', 'field_t': '1.5'}).json()['id']
aid = c.post(f'/api/exams/{eid}/analyses', headers=H, json={'mode': 'masque'}).json()['id']
while c.get(f'/api/analyses/{aid}', headers=H).json()['status'] not in ('done', 'error'):
    time.sleep(1)
print('patient', pid, 'exam', eid, 'analysis', aid)
