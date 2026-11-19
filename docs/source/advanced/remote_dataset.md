<!--- Copyright (c) 2025, NVIDIA CORPORATION.
SPDX-License-Identifier: BSD-3-Clause -->

# Remote Dataset

Megatron Energon supports the use of remote datasets. Since version >5.2.0, Energon file access is based on [Multi Storage Client (MSC)](https://github.com/NVIDIA/multi-storage-client).
This means you can train or validate with your data right from any storage by simply swapping the dataset path for a so-called _MSC URL_.

## Prerequisites

For using a remote dataset, install energon with one or more of the extras:
* `s3`
* `aistore`
* `azure-storage-blob`
* `google-cloud-storage`
* `oci`

like this:
```sh
pip install megatron-energon[s3,oci]
```

Set up the msc config as described in [Multi Storage Client documentation](https://nvidia.github.io/multi-storage-client/).
You can also use the rclone config with msc, as was described prior to 5.2.0.

For fast data loading we recommend to activate MSC local caching:

```yaml
cache:
  size: 500G
  use_etag: true
  eviction_policy:
    policy: "fifo"
    refresh_interval: 3600
  cache_backend:
    cache_path: /tmp/msc_cache # prefer to use local NVMe, but Lustre path also works
```

And point MSC to the config with 

```sh
export MSC_CONFIG=/path/to/msc_config.yaml
```


## The URL syntax

The syntax is a simple as 

```
msc://CONFIG_NAME/PATH
```

For example:

```
msc://coolstore/mainbucket/datasets/somedata
```

You can use this URL instead of paths to datasets in

* Functions like `get_train_dataset`, `get_val_dataset`
* Inside [metadataset](../basic/metadataset) specifications
* As arguments to `energon prepare`, `energon prepare-media`, or `energon lint`. Note that those may be slow for remote locations.
* Or as a path to [`energon mount`](energon-mount) to locally inspect your remote dataset 😎

Example usage:

```python
ds = get_train_dataset(
    'msc://coolstore/mainbucket/datasets/somedata',
    batch_size=1,
    shuffle_buffer_size=100,
    max_samples_per_sequence=100,
)
```

## DSS URLs

In environments that provide datasets through the NVIDIA Dataset cache layout, Energon can also resolve DSS paths:

```
dss://DATASET_NAME@VERSION/path/inside/dataset
```

The dataset name and version are required. The path is resolved under `NVDATASET_CACHE_DIR`, so that environment variable must point to the local dataset cache root before loading DSS paths.

## Shard lookahead callbacks

For WebDatasets, pass `shard_prefetch` and `shard_prefetch_count` through
`get_train_dataset` or the dataset factory. The callback runs inside each loading
worker and receives `(paths, active_count)`: a tuple of unique physical tar paths
and the number of currently active paths at its front. Remaining paths describe
upcoming slices in consumption order. With parallel iterators, the exact
interleaving of active slices is unspecified.

```python
def prefetch(paths, active_count):
    scheduler.replace_requests(paths, required=paths[:active_count])

# scheduler is supplied by your application; Energon performs no downloads.
ds = get_train_dataset(
    dataset_path,
    batch_size=32,
    worker_config=worker_config,
    shuffle_buffer_size=100,
    max_samples_per_sequence=None,
    parallel_shard_iters=1,
    shard_prefetch=prefetch,
    shard_prefetch_count=8,
)
```

The count includes active paths and must cover all parallel iterators. Plans are
bounded to the current epoch. A new plan is published before reading a different
active shard; an empty plan releases requests when iteration ends or closes.
Keep the callback picklable for multiprocessing. Do not change any RNG state in
the callback. Exceptions propagate, so storage failures need not be treated as
invalid samples.

Lookahead supports a single, unjoined WebDataset and sampling without replacement.
It does not alter sample order or saved state. After restore, the callback receives
a new plan reconstructed from the restored sampler. Downloads, retry policies,
cache capacity, and pin lifetimes belong to the application's scheduler.
