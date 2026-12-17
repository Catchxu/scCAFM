# scCAFM: notes for coding agents

Working conventions for this repository. Usage, installation and the repository layout are in
`README.md`; the data pipeline is in `data/README.md`. When a convention changes, edit this file
in the same commit.

## Display pages

Three pages present the project:

| Page | Source | Published at |
|---|---|---|
| GitHub README | `README.md` | github.com/Catchxu/scCAFM |
| Model card | `assets/README.md` | huggingface.co/kaichenxu/scCAFM |
| Dataset card | `tutorial_data/README.md`, `LICENSES.md`, `MANIFEST.tsv` | huggingface.co/datasets/kaichenxu/scCAFM-data |

- `assets/` and `tutorial_data/` are git-ignored local copies of the two Hugging Face
  repositories. Their files are edited there and uploaded with `hf upload`, never committed
  here.
- The three pages share a banner, a badge row, the author line, the intro paragraph, the model
  table and the citation block. A change to one of these goes into all three pages.
- Model facts on every page (layers, heads, width, latent factors, parameter counts, vocabulary
  size) come from `assets/config.json`.
- Shared images are in `docs/images/` (banner, overview, architecture, `tutorials/*.png`). The
  Hugging Face cards load them from
  `raw.githubusercontent.com/Catchxu/scCAFM/main/docs/images/`, so push GitHub before uploading
  a card, and treat renaming or removing an image as a change to all three pages.
- When the paper is online, replace "in press" in the header line, the paper badge and the
  BibTeX `note` with the DOI, volume and year, on all three pages.

## Website

- `website/` is the project site, published at https://catchxu.github.io/scCAFM/. A push to `main`
  that touches it runs `.github/workflows/website.yml`, which builds and deploys it.
- `cd website && npm ci && npm run serve` shows it at http://localhost:4321/scCAFM/. The build is
  one self-contained page, `dist/index.html`, plus `preview.jpg`, the image shown with shared links.
- The last screen repeats the README quick start, the author line and the BibTeX. When one of them
  changes, or the DOI replaces "in press", change `website/src/night.html` too.
- Figures on the page come from the paper's source data (`website/data/paper.json`).

## Hugging Face repositories

- `scripts/push_ckpt.sh` promotes a checkpoint package into `assets/` and uploads it.
- `assets/config.json` sits in the model repository's root so that the Hub counts downloads;
  its counter watches only a root `config.json`. Keep it free of `model_type` and
  `architectures` keys, and keep `library_name` out of the card metadata.
- `MANIFEST.tsv` lists the SHA-256 and byte size of every tutorial file. Update it whenever a
  file changes.
- `LICENSES.md` records the license of each source dataset. `cell_type_annotation/pbmc.h5ad`
  is Zheng68K (10x Genomics Fresh 68k PBMCs, CC BY 4.0).

## Tutorials

- Five notebooks in `docs/`. Each has a data folder of the same name in `tutorial_data/` and a
  thumbnail `docs/images/tutorials/<notebook>.png` used by the README gallery.
- The notebooks run in the pinned environment of the README's "Tutorial environment" section.

## Git

- Work on `main`. Commit and push when the user asks.
- This repository is public. Keep host names, user names and absolute server paths out of
  tracked files.
