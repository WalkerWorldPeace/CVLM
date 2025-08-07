import os
import sys
import tarfile
from scipy import io
import shutil
sys.path.append("..")
from name import *

VAL_SRC_DIR = '/path/to/ILSVRC2012/ILSVRC2012_img_val.tar'
VAL_DEST_DIR = '/path/to/imagenet/val'

def extract_val():
    with open(VAL_SRC_DIR, 'rb') as f:
        tar = tarfile.open(fileobj=f, mode='r:')
        if not os.path.isdir(VAL_DEST_DIR):
            os.makedirs(VAL_DEST_DIR)
        print("extract val dateset to >>>", VAL_DEST_DIR)
        names = tar.getnames()
        for name in names:
            tar.extract(name, VAL_DEST_DIR)

def move_valimg(val_dir='./val', devkit_dir='./ILSVRC2012_devkit_t12'):
    """
    move valimg to correspongding folders.
    val_id(start from 1) -> ILSVRC_ID(start from 1) -> WIND
    organize like:
    /val
       /n01440764
           images
       /n01443537
           images
        .....
    """
    # load synset, val ground truth and val images list
    synset = io.loadmat(os.path.join(devkit_dir, 'data', 'meta.mat'))

    ground_truth = open(os.path.join(devkit_dir, 'data', 'ILSVRC2012_validation_ground_truth.txt'))
    lines = ground_truth.readlines()
    labels = [int(line[:-1]) for line in lines]

    root, _, filenames = next(os.walk(val_dir))
    for filename in filenames:
        # val image name -> ILSVRC ID -> WIND
        val_id = int(filename.split('.')[0].split('_')[-1])
        ILSVRC_ID = labels[val_id - 1]
        WIND = synset['synsets'][ILSVRC_ID - 1][0][1][0]
        print("val_id:%d, ILSVRC_ID:%d, WIND:%s" % (val_id, ILSVRC_ID, WIND))

        # move val images
        output_dir = os.path.join(root, WIND)
        if os.path.isdir(output_dir):
            pass
        else:
            os.mkdir(output_dir)
        shutil.move(os.path.join(root, filename), os.path.join(output_dir, filename))

def unique_dir_name(base_path, name):
    counter = 1
    original_name = name
    while os.path.exists(os.path.join(base_path, name)):
        name = f"{original_name}_{counter}"
        counter += 1
    return name

if __name__ == '__main__':
    extract_val()
    move_valimg()
    # Path to the class names file and image directory
    class_names_file = 'classnames.txt'
    image_directory = '/path/to/imagenet/val'

    # Read the class names file and build a mapping dictionary
    folder_name_to_class_name = {}
    with open(class_names_file, 'r') as file:
        for line in file:
            parts = line.strip().split(maxsplit=1)
            if len(parts) == 2:
                folder_id, class_name = parts
                # Replace '/' with '_' in class names to avoid directory path issues
                folder_name_to_class_name[folder_id] = class_name.replace('/', '_')

    # Rename the directories
    for folder_name in os.listdir(image_directory):
        class_name = folder_name_to_class_name.get(folder_name)
        if class_name:
            target_path = os.path.join(image_directory, class_name)
            # Check if the target path already exists
            if os.path.exists(target_path):
                class_name = unique_dir_name(image_directory, class_name)
                target_path = os.path.join(image_directory, class_name)
            os.rename(
                os.path.join(image_directory, folder_name),
                target_path
            )

    original_val_dir = '/path/to/imagenet/val'
    new_val_dir = '/path/to/imagenet/imagenet1'

    imagenet_list = imagenet_list1

    os.makedirs(new_val_dir, exist_ok=True)

    for class_name in imagenet_list:
        original_class_path = os.path.join(original_val_dir, class_name)
        new_class_path = os.path.join(new_val_dir, class_name)
        if os.path.exists(original_class_path):
            shutil.move(original_class_path, new_class_path)
        else:
            os.mkdir(original_class_path)
            print(f"mkdir{original_class_path}")

    print("Data migration completed successfully.")
