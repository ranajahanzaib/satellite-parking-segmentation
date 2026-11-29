# Geographic split protocol

When verified city metadata is available, assign whole cities to train, validation and test groups, targeting 70%, 15% and 15% of eligible cities respectively. Balance groups only using predeclared metadata. Freeze assignments before training. Ensure no sample, duplicate imagery or overlapping footprint crosses a partition.

The current official train/test split supports conventional reproduction only. It is not geographic isolation. Leave-one-city-out evaluation and geographic domain-shift categories require verified locations and imagery attributes. The implementation reports geography as unavailable until evidence is imported.
