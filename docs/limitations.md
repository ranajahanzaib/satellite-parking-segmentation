# Current limitations

- No dataset assets are committed; a local acquisition is required.
- Public metadata does not support verified city assignments or geospatial footprints.
- No benchmark-scale training or inference runs have been completed. A configurable development trainer, one-update smoke path, and fixed-epoch official train/test runner exist. The official runner has not been run on complete source splits and does not establish geographic generalization.
- SegFormer B0/B1/B2 constructors and four-channel stems are implemented. The UTEL checkpoint is metadata only because its Hub repository lacks a model config/processor file and the published checkpoint is about 1.02 GB.
- Parking-Lot-15cities is not imported: the Hub viewer cannot detect supported data files; its archive and imagery terms have not been inspected.
- The API has read endpoints and one-at-a-time, single-process tiled inference jobs backed by SQLite. Annotation persistence, multi-process job workers and general experiment management are unavailable.
- The atlas and segmentation lab present explicit empty states until real artifacts are installed.
- Windowed GeoTIFF inference, SQLite job progress/cancellation, CRS-aware mask polygonization, boundary metrics, morphology-based refinement, connected-component object analysis and predictive entropy are implemented. COG creation, vector serialization, and resuming a job after process interruption remain unavailable.
- The geometric header artwork is a visual identity illustration, not satellite evidence.
