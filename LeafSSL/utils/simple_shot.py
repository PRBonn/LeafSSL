import numpy as np
from numpy import linalg as LA
from scipy.stats import mode
from LeafSSL.datasets.fewshot_ds import FewShotDataset


def compute_confidence_interval(data):
    """
    Compute 95% confidence interval
    :param data: An array of mean accuracy (or mAP) across a number of sampled episodes.
    :return: the 95% confidence interval for this data.
    """
    a = 1.0 * np.array(data)
    m = np.mean(a)
    std = np.std(a)
    pm = 1.96 * (std / np.sqrt(len(a)))
    return m, pm

def metric_class_type(gallery, query, train_label, test_label, shot, train_mean=None, norm_type='CL2N', num_NN=1, n_way=5):
    if norm_type == 'CL2N':
        gallery = gallery - train_mean
        gallery = gallery / LA.norm(gallery, 2, 1)[:, None]
        query = query - train_mean
        query = query / LA.norm(query, 2, 1)[:, None]
    elif norm_type == 'L2N':
        gallery = gallery / LA.norm(gallery, 2, 1)[:, None]
        query = query / LA.norm(query, 2, 1)[:, None]
    gallery = gallery.reshape(n_way, shot, gallery.shape[-1]).mean(1)
    train_label = train_label[::shot]
    subtract = gallery[:, None, :] - query
    distance = LA.norm(subtract, 2, axis=-1)
    idx = np.argpartition(distance, num_NN, axis=0)[:num_NN]
    nearest_samples = np.take(train_label, idx)
    out = mode(nearest_samples, axis=0)[0]
    out = out.astype(int)
    test_label = np.array(test_label)
    acc = (out == test_label).mean()
    return acc, out

def simple_shot_meta_evaluate(model,simple_shot_cfg, features_dict,dataset, train_mean=None, return_preds=False):
    try:
        tb = model.logger.experiment
    except Exception as e:
        print(f"Could not get TensorBoard logger from model. Exception: {e}")
        tb = None
    
    for n_way in simple_shot_cfg["n_way"]:
        for shot in simple_shot_cfg["shots"]:

            episode_ds = FewShotDataset(
                        n_way=n_way,
                        features_dict=features_dict,
                        dataset=dataset,
                        k_shot=shot,
                        k_validation_shots=simple_shot_cfg["validation_shots"],
                        q_queries=simple_shot_cfg["queries"],
                        total_episodes=simple_shot_cfg["episodes"],
                    )
            
            
            cl2n_list = []
            l2n_list = []
            l2_list = []
            preds_list = []
            for i in range(len(episode_ds)):
                episode = episode_ds[i]
                acc, out = metric_class_type(gallery=episode["support_x"], 
                            query=episode["query_x"], 
                            train_label=episode["support_y"], 
                            test_label=episode["query_y"], 
                            shot=shot, train_mean=train_mean,
                            norm_type='CL2N' if train_mean is not None else 'L2', n_way=n_way)

                l2_list.append(acc)
                cl2n_list.append(acc)
                # acc = metric_class_type(gallery=episode["support_x"], 
                #                         query=episode["query_x"], 
                #                         train_label=episode["support_y"], 
                #                         test_label=episode["query_y"], 
                #                         shot=shot, train_mean=train_mean,
                #                         norm_type='L2N', n_way=n_way)
                # l2n_list.append(acc)
                # acc,out = metric_class_type(gallery=episode["support_x"], 
                #                         query=episode["query_x"], 
                #                         train_label=episode["support_y"], 
                #                         test_label=episode["query_y"], 
                #                         shot=shot, train_mean=train_mean,
                #                         norm_type='L2', n_way=n_way)
                # l2_list.append(acc)
                preds_list.append(out)
            cl2n_mean, cl2n_conf = compute_confidence_interval(cl2n_list)
            # l2n_mean, l2n_conf = compute_confidence_interval(l2n_list)
            # l2_mean, l2_conf = compute_confidence_interval(l2_list)
            print(f"Simple shot evaluation - {n_way}-way {shot}-shot: Accuracy: {cl2n_mean:.4f} ± {cl2n_conf:.4f}")
            if return_preds:
                return preds_list
            if tb is not None:
                tb.add_scalar(f"SimpleShot/{n_way}_nway_shots_vs_acc_mean", cl2n_mean, shot)
                tb.add_scalar(f"SimpleShot/{n_way}_nway_shots_vs_acc_ci95", cl2n_conf, shot)
            # print(f"Simple shot evaluation - {n_way}-way {shot}-shot: Accuracy: {l2n_mean:.4f} ± {l2n_conf:.4f}")
            # tb.add_scalar(f"SimpleShot/{n_way}_nway_shots_vs_acc_mean_L2N", l2n_mean, shot)
            # tb.add_scalar(f"SimpleShot/{n_way}_nway_shots_vs_acc_ci95_L2N", l2n_conf, shot)
            # print(f"Simple shot evaluation - {n_way}-way {shot}-shot: Accuracy: {l2_mean:.4f} ± {l2_conf:.4f}")
            # tb.add_scalar(f"SimpleShot/{n_way}_nway_shots_vs_acc_mean_L2", l2_mean, shot)
            # tb.add_scalar(f"SimpleShot/{n_way}_nway_shots_vs_acc_ci95_L2", l2_conf, shot)