# Dataset sources and provenance

## ParkSeg12k

Canonical source: [UTEL-UIUC/parkseg12k](https://huggingface.co/datasets/UTEL-UIUC/parkseg12k). The current viewer reports 12,617 rows, a `train` split of about 11.4k rows, two splits total, and 512 × 512 image columns named `mask`, `rgb` and `nir`. The dataset card says annotations were created by correcting and processing Parking Reform Network and OpenStreetMap data. Preserve the source split; it is not a city-held-out protocol.

The CLI defaults to a bounded local sample. It reports the Hugging Face dataset fingerprint as a revision proxy; this is not a signed release identifier. Pixel checksums are computed over decoded pixel arrays by the manifest builder. Unknown geography, CRS, imagery source and acquisition dates remain null.

## UTEL checkpoint

The [published model card](https://huggingface.co/UTEL-UIUC/SegFormer-large-parking) identifies a SegFormer checkpoint trained on the paper's dataset and lists Apache-2.0. The Hub metadata at revision `74a2d1cb9a71c855d0922bd4659c6fc469d5c648` lists only `best_model.ckpt` (about 1.02 GB) and a README; it does not provide a Transformers `config.json` or image processor config. The upstream mapping tool describes B5 initialization and a GeoJSON workflow, but its current inference source does not document how that hosted checkpoint is loaded. The checkpoint was not downloaded or executed. It is listed as metadata only, with channel count/preprocessing unverified. Treat overlap with ParkSeg12k as expected; it is not an independent geographic test.

## Reference polygons

The [Parking-Lot-15cities dataset card](https://huggingface.co/datasets/UTEL-UIUC/Parking-Lot-15cities) describes off-street parking lots for 15 U.S. cities generated using the UTEL segmentation pipeline. Hub metadata at revision `ab91b532276d53aa41f3e3055f46b7f5736ca4ff` lists a 101.7 MB ZIP; the dataset viewer cannot detect a supported data file. The card lists Apache-2.0, but the archive and underlying imagery terms have not been inspected. It is not imported. If added later, keep its polygons contextual and never use them as independent segmentation ground truth.

## License caution

Public availability does not establish unrestricted redistribution rights for imagery. Acquire for local research, retain source attribution and inspect upstream terms before publishing imagery or derived assets.
