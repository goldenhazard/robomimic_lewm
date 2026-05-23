"""
Script for splitting a dataset hdf5 file into training and validation trajectories.

Args:
    dataset (str): path to hdf5 dataset

    filter_key (str): if provided, split the subset of trajectories
        in the file that correspond to this filter key into a training
        and validation set of trajectories, instead of splitting the
        full set of trajectories

    ratio (float): validation ratio, in (0, 1). Defaults to 0.1, which is 10%.

Example usage:
    python split_train_val.py --dataset /path/to/demo.hdf5 --ratio 0.1
"""
import os
import argparse
import h5py
import numpy as np

from robomimic.utils.file_utils import create_hdf5_filter_key

# Create a new group in the destination file
def copy_group(src, dst):
    # Copy all datasets and groups from source to destination
    for name, item in src.items():
        if isinstance(item, h5py.Dataset):
            src.copy(item.name, dst, name)
        elif isinstance(item, h5py.Group):
            new_dst = dst.create_group(name)
            copy_group(item, new_dst)
    
    # Copy all attributes
    for key, value in src.attrs.items():
        dst.attrs[key] = value

def merge_hdf5_dataset(args):
    """
    Splits data into training set and validation set from HDF5 file.

    Args:
        dataset1 (str): path to the dataset 1

        dataset2 (str): path to the dataset 2

        num1 (int): the number of demonstrations you want to get from dataset 1

        num2 (int): the number of demonstrations you want to get from dataset 2
    """
    # create the output dataset
    output_path = os.path.join(os.path.dirname(args.dataset1), args.output_name)
    f_out       = h5py.File(output_path, "w")
    data_grp    = f_out.create_group("data")

    # retrieve number of demos
    dataset_all   = [args.dataset1, args.dataset2]
    num_all       = [args.num1, args.num2]
    
    # initialize variables
    env_args_all  = []
    demos_final   = []
    num_total     = 0
    demo_count    = 0

    # input sanity check
    for iter, dataset_path in enumerate(dataset_all):
        f_iter = h5py.File(dataset_path, "r")
        data_grp_iter = f_iter["data"]
        
        env_args  = data_grp_iter.attrs["env_args"]
        env_args_all.append(env_args)

        demos     = list(data_grp_iter.keys())
        num_demos = len(demos)

        assert env_args_all[0] == env_args, f"The environment configuration is inconsistent. Cannot merge it."
        assert num_all[iter] <= num_demos, f"The specified number {num_all[iter]} should be smaller than {num_demos} demonstrations in {iter}th dataset"

        inds = np.argsort([int(elem[5:]) for elem in demos])
        
        if args.shuffle: 
            np.random.shuffle(inds)

        inds = inds[:num_all[iter]]
        
        demos = [demos[i] for i in inds]

        for demo in demos:
            data_grp.create_group("demo_{}".format(demo_count))
            
            src_demo = data_grp_iter[demo]
            dst_demo = data_grp[f"demo_{demo_count}"]

            copy_group(src_demo, dst_demo)

            demo_count += 1
            num_total  += src_demo.attrs["num_samples"]

        print(f"{num_all[iter]} demonstrations are extracted out of {num_demos} demonstrations")

        f_iter.close()
    
    data_grp.attrs["env_args"] = env_args
    data_grp.attrs["total"]    = num_total
    
    f_out.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset1",
        type=str,
        help="path to hdf5 dataset",
        required = True
    )

    parser.add_argument(
        "--dataset2",
        type=str,
        help="path to hdf5 dataset",
        required = True
    )

    parser.add_argument(
        "--num1",
        type=int,
        help="the number of demonstrations to extract from first dataset",
        required = True
    )

    parser.add_argument(
        "--num2",
        type=int,
        help="the number of demonstrations to extract from second dataset",
        required = True
    )

    parser.add_argument(
        "--output_name",
        type=str,
        help="the name of the merged dataset, just give name",
        required = True
    )

    parser.add_argument(
        "--shuffle",
        type=bool,
        help="whether to shuffle each dataset",
        default = True
    )

    args = parser.parse_args()

    # seed to make sure results are consistent
    np.random.seed(0)

    merge_hdf5_dataset(args)