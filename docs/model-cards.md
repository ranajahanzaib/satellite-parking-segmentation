# Model cards

## SegFormer B0 RGB and RGB+NIR

Built with Hugging Face Transformers SegFormer using two labels (`background`, `parking`). B0, B1 and B2 have separate Mix Transformer configurations. The smoke workflow uses B0 with random initialization. The optional ADE-pretrained constructor loads NVIDIA's matching model weights and replaces the label head; that pretrained initialization path has not been validated. RGB+NIR preserves the RGB stem and initializes its fourth channel using an explicit mean, zero or random strategy.

## UTEL SegFormer Large

The public model card identifies a SegFormer trained on the paper's dataset and lists Apache-2.0. Hub metadata exposes a 1.02 GB `.ckpt` but no standard Transformers config or processor file. The channel count, labels and preprocessing for that checkpoint have not been verified, so it remains metadata only. ParkSeg12k overlap is expected; it cannot serve as an independent geographic baseline.
