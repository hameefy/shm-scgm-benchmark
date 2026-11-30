# Test images

Put grey-scale (or colour: converted to grey) images here as `<name>.png` (also .jpg, .bmp, .tif, .pgm).  File names
(lower case) are the image names used in `config.py`:

| name | used in | size used |
|---|---|---|
| `cameraman` | Chen-Zhou problems (incl. the starting-point table); salt-and-pepper | 128 x 128 (cz), 256 x 256 (sp) |
| `boat` | Chen-Zhou problems; salt-and-pepper | 128 x 128 (cz), 256 x 256 (sp) |
| `hill`, `man` | salt-and-pepper (as in the HM-SCGM study) | 256 x 256 |
| `phantom` | generated in code (modified Shepp-Logan), no file needed | 128 |

The `lena` image is not used (several publishers no longer accept it).

Images of other sizes are resized (bicubic) to the stated size.  Missing images are reported as SKIPPED by
`python main_run_benchmarks.py --preset full --out x --list` and in `protocol.txt`; nothing is skipped silently.
The image files are not distributed with this repository because of their licences; the README in the repository
root says where to obtain them.
