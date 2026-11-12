from os.path import join, dirname, abspath
import yaml
import torch
import matplotlib.pyplot as plt
from LeafSSL.datasets.fewshot_ds import FewShotDataset
from LeafSSL.datasets.datamodule import PlantDataModule
from LeafSSL.debug.utils import to_img
from LeafSSL.utils.utils import make_transform

cfg_path = join(dirname(abspath(__file__)), '../config/sigreg_from_scratch.yaml')
cfg = yaml.safe_load(open(cfg_path))
data = PlantDataModule(cfg)
data.setup()

n_way = 5
k_shot = 2
k_validation_shots = 4
q_queries = 5

dataset = data.evaluation_ds
id_by_class = dataset.get_id_by_class()

leaf_images = {}
transform = make_transform()


image_id_to_path = {}
image_id_to_index = {}
for i, (out) in enumerate(dataset.index_map):
    image_id_to_path[out[3]] = (out[1], out[0])
    image_id_to_index[out[3]] = i

fewshot_ds = FewShotDataset(
    features_dict={k: torch.randn(512) for k in image_id_to_path.keys()},
    n_way=n_way,
    k_shot=k_shot,
    k_validation_shots=k_validation_shots,
    q_queries=q_queries,
    total_episodes=10,
    dataset=dataset
)



for i, ep in enumerate(fewshot_ds):
    support_ids = fewshot_ds.episodes[i]["support_x"]
    query_ids = fewshot_ds.episodes[i]["query_x"]
    support_val_ids = fewshot_ds.episodes[i]["support_val_x"]

    support_y = ep["support_y"]
    support_val_y = ep["support_val_y"]
    query_y = ep["query_y"]

    class_data = []
    max_items = 0

    for class_idx in range(n_way):
        class_support = [(i, support_ids[i]) for i in range(len(support_ids)) if support_y[i].item() == class_idx]
        class_val = [(i, support_val_ids[i]) for i in range(len(support_val_ids)) if support_val_y[i].item() == class_idx]
        class_query = [(i, query_ids[i]) for i in range(len(query_ids)) if query_y[i].item() == class_idx]
        
        n_items = len(class_support) + len(class_val) + len(class_query)
        max_items = max(max_items, n_items)
        class_data.append((class_support, class_val, class_query, n_items))

    fig, axs = plt.subplots(n_way, max_items, figsize=(max_items * 1.5, n_way * 2))

    if n_way == 1:
        axs = axs.reshape(1, -1)

    for class_idx in range(n_way):
        for col in range(max_items):
            axs[class_idx, col].axis('off')
        
        class_support, class_val, class_query, n_items = class_data[class_idx]
        col = 0
        
        for _, image_id in class_support:
            ax = axs[class_idx, col]
            if image_id in image_id_to_path:
                img_tensor, _, _, _ = dataset[image_id_to_index[image_id]]

                ax.imshow(to_img(img_tensor))
            ax.set_title(f"Sup: {image_id_to_path[image_id][1]}")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.axis('on')
            col += 1
        
        for _, image_id in class_val:
            ax = axs[class_idx, col]
            if image_id in image_id_to_path:
                img_tensor, _, _, _ = dataset[image_id_to_index[image_id]]
                ax.imshow(to_img(img_tensor))
            ax.set_title(f"Val: {image_id_to_path[image_id][1]}")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.axis('on')
            col += 1
        
        for _, image_id in class_query:
            ax = axs[class_idx, col]
            if image_id in image_id_to_path:
                img_tensor, _, _, _ = dataset[image_id_to_index[image_id]]
                ax.imshow(to_img(img_tensor))
            ax.set_title(f"Qry: {image_id_to_path[image_id][1]}")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.axis('on')
            col += 1

    fig.suptitle(f"{n_way}-way, {k_shot}-shot, {k_validation_shots}-val, {q_queries}-query")
    plt.tight_layout()
    plt.show()
