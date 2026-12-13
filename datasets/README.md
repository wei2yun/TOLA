# CTR training data

Training uses the scene training LMDB from [FudanVI's Chinese text recognition benchmark](https://github.com/FudanVI/benchmarking-chinese-text-recognition).
Obtain the data from the provider under its terms.

## Prepare a sample index

Save one zero-based integer per line in a UTF-8 text file. Each integer selects
an image and its transcription from the same LMDB. For index `i`, the loader
reads the keys `image-%09d` and `label-%09d` with the number `i + 1`.
Keep the index order and training seed the same across runs to reuse a split.

## Connect the data

From the repository root, set `SCENE` to the directory containing
`scene_train/data.mdb` and `INDEX` to your sample index file. Run these
commands once to use the default configuration.

```bash
SCENE=/absolute/path/to/benchmark_dataset/scene
INDEX=/absolute/path/to/your/sample_indices.txt
mkdir -p datasets/ctr_tsrt_train
ln -s "$SCENE/scene_train" datasets/ctr_tsrt_train/hq_lmdb
ln -s "$INDEX" datasets/ctr_tsrt_train/selected_hq_images_index.txt
```

Alternatively, set `data.hq_lmdb` and `data.index_txt` in
[`configs/tola_train.yaml`](../configs/tola_train.yaml) to the LMDB directory
and your index file. The trainer randomly splits the selected samples using
`data.val_ratio` (default `0.02`). The split sizes depend on your selection.
