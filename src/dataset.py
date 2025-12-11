from mrcnn.utils import Dataset
import os
import numpy as np
from PIL import Image

class AccidentDataset(Dataset):
    def __init__(self, dataset_dir=None, subset=None, batch_size=1, shuffle=True):
       super().__init__()
       self.dataset_dir = dataset_dir
       self.subset = subset
       self.batch_size = batch_size
       self.shuffle = shuffle

       if dataset_dir and subset:
           self.load_dataset(dataset_dir, subset)
        
    def load_dataset(self, dataset_dir, subset):

        self.add_class("bdd100k", 1, "person")
        self.add_class("bdd100k", 2, "car")
        self.add_class("bdd100k", 3, "truck")
        
        image_dir = os.path.join(dataset_dir, subset)
        mask_dir = os.path.join(dataset_dir, 'labels', subset)

        
        for filename in os.listdir(image_dir):
            if not filename.endswith(".jpg"):
                continue
            print("Adding image:", filename)
            image_path = os.path.join(image_dir, filename)
            mask_path = os.path.join(mask_dir, filename.replace(".jpg", "_train_id.png"))
            if os.path.exists(mask_path):
                self.add_image(
                    source="bdd100k",
                    image_id=filename,
                    path=image_path,
                    mask_path=mask_path
                )
            else:
                print("Mask not found for:", filename)

    def load_mask(self, image_id):
        info = self.image_info[image_id]
        mask_path = info["mask_path"]
        mask_image = np.array(Image.open(mask_path))

        class_ids = np.unique(mask_image)
        class_ids = class_ids[class_ids != 0]

        # Map original labels to internal class IDs
        id_map = {
                  11: 1, #person
                  13: 2, #car
                  14: 3, #truck
                 }
        
        masks = []
        ids = []
        for cid in class_ids:

            if cid not in id_map:
               continue  # skip unknown classes

            obj_mask = (mask_image == cid).astype(np.uint8)
            masks.append(obj_mask)
            ids.append(id_map[cid])

        if masks:
            mask = np.stack(masks, axis=-1)
            return mask, np.array(ids)
        else:
            return np.empty((0, 0, 0)), np.array([])