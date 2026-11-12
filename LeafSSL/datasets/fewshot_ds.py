import csv
import os
import random
import torch
from torch.utils.data import Dataset
import torch.distributed as dist
import os
import csv
import random
import torch
from torch.utils.data import Dataset


class FewShotDataset(Dataset):
    def __init__(
        self,
        features_dict,
        n_way,
        k_shot: int,
        k_validation_shots: int,
        q_queries,
        total_episodes: int,
        dataset,
        splits_dir: str = "splits",
        seed: int = 42,
    ):
        super().__init__()


        self.features_dict = features_dict
        self.n_way = n_way
        self.k_shot = k_shot
        self.k_validation_shots = k_validation_shots
        self.q_queries = q_queries
        self.total_episodes = total_episodes
        self.all_image_id_by_class = dataset.get_id_by_class()
        self.seed = seed
        self.world_size = torch.distributed.get_world_size() if torch.distributed.is_available() and torch.distributed.is_initialized() else 1

        os.makedirs(splits_dir, exist_ok=True)
        self.image_id_by_class = [{} for _ in range(len(self.all_image_id_by_class))]
        self.nested_labels = False
        for i, class_dict in enumerate(self.all_image_id_by_class):
            for outer_key, value in class_dict.items():
                if isinstance(value, dict):
                    self.nested_labels = True
                    # Double nested: date -> label -> ids
                    date = outer_key
                    for label, ids in value.items():
                        for id in ids:
                            if id in self.features_dict:
                                name_id = id
                                self.image_id_by_class[i] \
                                    .setdefault(date, {}) \
                                    .setdefault(label, []) \
                                    .append(id)
                else:
                    # Flat: label -> ids
                    label = outer_key
                    ids = value
                    for id in ids:
                        if id in self.features_dict:
                            name_id = id
                            self.image_id_by_class[i] \
                                .setdefault(label, []) \
                                .append(id)
        
        

        world_size = dist.get_world_size() if dist.is_initialized() else 1

        filename = (
            f"splits-dsname-{dataset.name}_"
            f"{f'last_id-{name_id}_' if world_size > 1 else ''}"
            f"dslen-{len(dataset)}_"
            f"{n_way}-way-{k_shot}-shot-{k_validation_shots}-val_shot-"
            f"{q_queries}-queries-{total_episodes}-episodes.csv"
        )

        self.split_csv_path = os.path.join(splits_dir, filename)
      
        if not self.nested_labels:
            self.valid_classes = [
                c for c in self.image_id_by_class[0].keys()
                if ((len(self.image_id_by_class[0][c]) >= (k_shot + k_validation_shots) and c in self.image_id_by_class[1] and len(self.image_id_by_class[1][c]) >= q_queries) if len(self.image_id_by_class) > 1 else len(self.image_id_by_class[0][c]) >= (k_shot + k_validation_shots + q_queries  ))
            ]
            print(f"Valid classes for few-shot: {len(self.valid_classes)} out of {len(self.image_id_by_class[0])}")
        else:
            self.valid_classes = {}

            for date in self.image_id_by_class[0]:
                self.valid_classes[date] = [
                    c for c in self.image_id_by_class[0][date]
                    if (
                        (
                            len(self.image_id_by_class[0][date][c]) >= (k_shot + k_validation_shots)
                            and len(self.image_id_by_class) > 1
                            and date in self.image_id_by_class[1]
                            and c in self.image_id_by_class[1][date]
                            and len(self.image_id_by_class[1][date][c]) >= q_queries
                        )
                        if len(self.image_id_by_class) > 1
                        else len(self.image_id_by_class[0][date][c]) >= (
                            k_shot + k_validation_shots + q_queries
                        )
                    )
                ]
            for date in self.valid_classes:
                print(f"Valid classes at {date} for few-shot: {len(self.valid_classes[date])} out of {len(self.image_id_by_class[0][date])}")
            for date in self.image_id_by_class[0]:
                if len(self.valid_classes[date]) < self.n_way:
                    self.valid_classes.pop(date)

        if self.world_size > 1:
            self.episodes = self.create_splits(write_csv=False)
        else:
            if not os.path.exists(self.split_csv_path):
                self.create_splits(write_csv=True)

            self.episodes = self.load_splits()

    def create_splits(self, write_csv: bool = True):
        rng = random.Random(self.seed)
        episodes = {}

        writer = None
        if write_csv:
            f = open(self.split_csv_path, "w", newline="")
            writer = csv.writer(f)
            writer.writerow(["episode", "type", "image_id", "new_label", "class"])

        try:
            for ep in range(self.total_episodes):
                if self.nested_labels:
                    date = rng.sample(list(self.valid_classes.keys()), 1)[0]
                    valid_classes = self.valid_classes[date]
                    image_id_by_class = [split_image_id_by_class[date] for split_image_id_by_class in self.image_id_by_class]
                else:
                    valid_classes = self.valid_classes
                    image_id_by_class = self.image_id_by_class

                support = []
                support_val = []
                query = []

                classes = rng.sample(valid_classes, self.n_way)
                episodes[ep] = {
                    "support_x": [],
                    "support_y": [],
                    "support_val_x": [],
                    "support_val_y": [],
                    "query_x": [],
                    "query_y": [],
                    "support_cls": [],
                    "support_val_cls": [],
                    "query_cls": [],
                }

                for new_label, cls in enumerate(classes):
                    
                    if len(image_id_by_class) > 1:

                        support_ids = rng.sample(
                            image_id_by_class[0][cls],
                            self.k_shot + self.k_validation_shots,
                        )

                        for j, image_id in enumerate(support_ids):
                            if j < self.k_shot:
                                support.append((image_id, new_label, cls))
                            else:
                                support_val.append((image_id, new_label, cls))

                        query_ids = rng.sample(
                            image_id_by_class[1][cls],
                            self.q_queries,
                        )

                        for image_id in query_ids:
                            query.append((image_id, new_label, cls))
                    else:
                        support_query_ids = rng.sample(
                            image_id_by_class[0][cls],
                            self.k_shot + self.k_validation_shots + self.q_queries,
                        )

                        for j, image_id in enumerate(support_query_ids):
                            if j < self.k_shot:
                                support.append((image_id, new_label, cls))
                            elif j < self.k_shot + self.k_validation_shots:
                                support_val.append((image_id, new_label, cls))
                            else:
                                query.append((image_id, new_label, cls))

                for idx, new_label, label in support:
                    if writer is not None:
                        writer.writerow([ep, "support", idx, new_label, label])
                    episodes[ep]["support_x"].append(idx)
                    episodes[ep]["support_y"].append(new_label)
                    episodes[ep]["support_cls"].append(label)

                for idx, new_label, label in support_val:
                    if writer is not None:
                        writer.writerow([ep, "support_val", idx, new_label, label])
                    episodes[ep]["support_val_x"].append(idx)
                    episodes[ep]["support_val_y"].append(new_label)
                    episodes[ep]["support_val_cls"].append(label)

                for idx, new_label, label in query:
                    if writer is not None:
                        writer.writerow([ep, "query", idx, new_label, label])
                    episodes[ep]["query_x"].append(idx)
                    episodes[ep]["query_y"].append(new_label)
                    episodes[ep]["query_cls"].append(label)
        finally:
            if writer is not None:
                f.close()

        return episodes

    def load_splits(self):
        episodes = {}

        with open(self.split_csv_path, "r") as f:
            reader = csv.DictReader(f)

            for row in reader:
                ep = int(row["episode"])
                image_id = row["image_id"]
                new_label = int(row["new_label"])         
                original_cls = row["class"] 
                typ = row["type"]

                if ep not in episodes:
                    episodes[ep] = {
                        "support_x": [],
                        "support_y": [],
                        "support_val_x": [],
                        "support_val_y": [],
                        "query_x": [],
                        "query_y": [],
                        "support_cls": [],
                        "support_val_cls": [],
                        "query_cls": [],
                    }

                if typ == "support":
                    episodes[ep]["support_x"].append(image_id)
                    episodes[ep]["support_y"].append(new_label)
                    episodes[ep]["support_cls"].append(original_cls)

                elif typ == "support_val":
                    episodes[ep]["support_val_x"].append(image_id)
                    episodes[ep]["support_val_y"].append(new_label)
                    episodes[ep]["support_val_cls"].append(original_cls)

                elif typ == "query":
                    episodes[ep]["query_x"].append(image_id)
                    episodes[ep]["query_y"].append(new_label)
                    episodes[ep]["query_cls"].append(original_cls)

        return episodes

    def __len__(self):
        return self.total_episodes
    
    def get_all_ids(self):
        all_ids = set()
        for ep in self.episodes.values():
            all_ids.update(ep["support_x"])
            all_ids.update(ep["support_val_x"])
            all_ids.update(ep["query_x"])
        return all_ids

    def __getitem__(self, index):
        ep = self.episodes[index]
        support_x = torch.stack([self.features_dict[image_id] for image_id in ep["support_x"]])
        support_y = torch.tensor(ep["support_y"], dtype=torch.long)
        support_val_x = torch.stack([self.features_dict[image_id] for image_id in ep["support_val_x"]]) if ep["support_val_x"] else None
        support_val_y = torch.tensor(ep["support_val_y"], dtype=torch.long) if ep["support_val_y"] else None
        query_x = torch.stack([self.features_dict[image_id] for image_id in ep["query_x"]])
        query_y = torch.tensor(ep["query_y"], dtype=torch.long)

        return {
            "support_x": support_x,
            "support_y": support_y,
            "support_val_x": support_val_x,
            "support_val_y" : support_val_y,
            "query_x": query_x,
            "query_y": query_y,
        }
    

def episodic_collate(batch):
    return {
        k: torch.stack([b[k] for b in batch])
        for k in batch[0]
    }