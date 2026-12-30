# WISER — WISE Image Super-resolution to Spitzer

We present WISER, a deep-learning framework that recovers Spitzer-resolution
morphology and photometry from WISE W1 imaging. The model maps 14 x 14 pixel
WISE W1 cutouts (3.4 micron, ~2.75" per pixel) onto 64 x 64 pixel Spitzer IRAC
Ch1 cutouts (3.6 micron, ~0.6" per pixel), a factor of ~4.6 gain in linear
resolution, using paired observations of the COSMOS field where the two missions
overlap. The motivation is straightforward: WISE provides *all*-sky coverage at
~6" resolution, whereas the sharper Spitzer imaging exists only over the limited
fields that Spitzer pointed observations could reach. A model trained on the
overlap can, in principle, be applied wherever WISE data exist.

The accompanying paper is published in The Astrophysical Journal,
[ApJ 1014, 83 (2027)](https://doi.org/10.3847/1538-4357/aec6a5), and a
preprint is available at
[arXiv:2607.14295](https://arxiv.org/abs/2607.14295). Please cite it if you
use this code or the trained models.

## Method

The core network is an Enhanced Residual Channel Attention Network (Enhanced
RCAN), adapted from the RCAN architecture of Zhang et al. (2018) for the
low-resolution, source-crowded cutouts *typical* of deep COSMOS imaging. We
train it with a source-focused composite loss that combines a weighted Huber
term, a structural-similarity term, and a spatial-gradient term, together with
progressive supervision at intermediate output scales. The training sample comprises
~368,000 paired cutouts drawn uniformly within the WISE/Spitzer overlap, with
53,031 held out for testing. Train, validation and test are split by sky
position rather than by catalog source, with a buffer between the regions, so
no test cutout shares a pixel with any training cutout. See
`src/make_disjoint_split.py`.

## Results

On the held-out test set the model achieves a mean SSIM of ~0.43, and recovers
aperture flux at the central catalog position to a median relative error of
~27% on the peak aperture and ~16% on the integrated aperture, a factor of
~1.1-1.4 improvement over bicubic and bilinear interpolation. The gain reaches
~1.9x on the faint half of the test set. At the 3-5" separations where WISE
blends sources that Spitzer resolves, the model recovers ~36% of
Spitzer-detectable source peaks, compared with ~9% for bicubic upsampling, and
reaches 50% recall at a peak flux of 19 uJy against 51 uJy for bicubic. These
results suggest that the model performs genuine resolution enhancement and
source deblending rather than simple sharpening, although we caution that the
characteristic failure mode is an oversmoothing of source profiles that
redistributes flux from source cores into the surrounding wings.

## Repository layout

- `src/` — the pipeline and evaluation code.
- `configs/` — one JSON configuration file per pipeline stage (four in total).
  Paths are relative (`./data/...`, `./model_histories/...`); edit them to match
  your local layout.

## Pipeline

The stages are run in order, each consuming the outputs of the previous one:

    python src/create_paired_dataset.py     --config configs/pairwise_data_config.json
    python src/preprocess_data.py           --config configs/preprocess_config.json
    python src/make_disjoint_split.py       --processed ./model_histories/processed_data
    python src/train_super_resolution.py    --config configs/train_config.json
    python src/evaluate_super_resolution.py --config configs/eval_config.json

This repository provides the core super-resolution pipeline. The interpolation
and Simple-CNN baselines, together with the aperture-photometry, deblending, and
companion-recovery analyses, are described in the companion paper.

## Data availability

The imaging and catalog inputs are drawn *entirely* from public archives and are
not redistributed here. Reproducing the paired dataset requires the unWISE W1
coadd tiles (Lang 2014), the Spitzer IRAC Ch1 COSMOS mosaic, and the COSMOS2020
photometric catalog (Weaver et al. 2022). The configuration files expect these
products under `./data/`, which is deliberately excluded from version control.

## Citation

If you make use of this code, please cite the companion paper and the RCAN
architecture on which the network is based (Zhang et al. 2018).

    Rezaee, S., Hemmati, S., Mobasher, B., Reddy, N. A., Fetherolf, T.,
    de la Vega, A., Moharrami Allafi, N., & Miri, S. 2027,
    Enhancing WISE Infrared Imaging to Spitzer Resolution Using Deep
    Learning Superresolution, ApJ, 1014, 83,
    doi:10.3847/1538-4357/aec6a5
