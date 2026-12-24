# Retracing and Restoring: Chronological Context Preservation for Effective Dynamic Recommendation
<img width="1764" height="518" alt="image" src="https://github.com/user-attachments/assets/fe751539-f95b-4a53-b453-a082e5cfe3e9" />

This repository provides a reference implementation of TraceRec as described in the following paper "[Retracing and Restoring: Chronological Context Preservation for Effective Dynamic Recommendation](https://doi.org/10.1145/3774904.3792407)", published at ACM Web Conference 2026 (full paper).

## Requirements
The experiments were run with Python 3.8, PyTorch 2.4.1 and CUDA 12.4. A CUDA-capable GPU is required.
The full conda environment is provided in ```tracerec.yaml```:
```
conda env create -f tracerec.yaml
conda activate dyrec12.4
```

## Inputs
Datasets are read from ```<data_dir>/<dataset>/```. Set the root directory with ```--data_dir``` (default: ```/home/user/KMJ/DyRec/dataset```), e.g. ```--data_dir ./dataset```:
```
dataset/
├── wikipedia/wikipedia.csv
├── mooc/mooc.csv
├── lastfm/lastfm.csv
├── video/video.csv
├── yoochoosebuy/yoochoosebuy.csv
└── douban_movie/
    ├── douban_movie.csv
    └── item_feat.csv
```

+ All datasets except Douban Movie: comma-separated file with one header line. Each row is ```user_id, item_id, timestamp, state_label, feature_1, ..., feature_n```. The state label column is read but not used.
+ Douban Movie: tab-separated file without a header. Each row is ```user_id, item_id, rating, timestamp```. ```item_feat.csv``` holds one line of space-separated integer features per item, where line *i* (0-based) belongs to item id *i*.

Timestamps are shifted so that the first interaction starts at 0. The dataset is preprocessed through ```library_data.py```.

## Outputs
The best model is saved in the ```best_models``` folder, and its accuracy is recorded in the ```log``` folder.

## Usage
To run TraceRec on different datasets, use the following commands:
+ For LastFM:
```
python tracerec.py --dataset=lastfm --num_path_u=15 --num_path_i=15 --aggregation_method=GRU --seed=0 --gpu=1 --project
```

+ For MOOC:
```
python tracerec.py --dataset=mooc --num_path_u=35 --num_path_i=20 --aggregation_method=lstm --seed=0 --gpu=1 --project 
```

+ For Wikipedia:
```
python tracerec.py --dataset=wikipedia --num_path_u=10 --num_path_i=45 --aggregation_method=concat --seed=0 --gpu=1 --project 
```

+ For Yoochoose:
```
python tracerec.py --dataset=yoochoosebuy --num_path_u=20 --num_path_i=5 --aggregation_method=lstm --seed=0 --gpu=1 --project 
```

+ For Douban Movie:
```
python tracerec.py --dataset=douban_movie --num_path_u=20 --num_path_i=10 --aggregation_method=lstm --seed=0 --gpu=1 --project
```

+ For Amazon-Video:
```
python tracerec.py --dataset=video --num_path_u=20 --num_path_i=15 --aggregation_method=lstm --seed=0 --gpu=1 --project 
```
