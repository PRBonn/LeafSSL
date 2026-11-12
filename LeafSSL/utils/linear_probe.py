import math

import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader
from LeafSSL.datasets.fewshot_ds import FewShotDataset, episodic_collate

def batched_linear_probe(
    episodes,
    num_classes,
    device,
    tb_logger,
    batch_size_list,
    shots,
    lr_list=[0.005, 0.01, 0.1, 0.2],
    wd_list=[0.0, 1e-4, 1e-3, 1e-2, 5e-2],
    epochs=[5000]
):
    support_x = episodes["support_x"].to(device)  # [E, S, D]
    support_y = episodes["support_y"].to(device)  # [E, S]
    support_val_x = episodes["support_val_x"].to(device)  # [E, S, D]
    support_val_y = episodes["support_val_y"].to(device)  # [E, S]
    query_x   = episodes["query_x"].to(device)    # [E, Q, D]
    query_y   = episodes["query_y"].to(device)    # [E, Q]

    E, S, D = support_x.shape
    S_val = support_val_x.size(1)

    best_val_loss = torch.zeros(E, requires_grad=False)+float("inf")
    best_params = list(range(E))
    best_weights = torch.zeros(E, num_classes, D, device=device)
    best_bias = torch.zeros(E, num_classes, device=device)

    # ---- GRID SEARCH ----
    for lr in lr_list:
        for wd in wd_list:
            for max_epoch in epochs:
                for B in batch_size_list:
                    # initialize probe
                    weights = torch.zeros(E, num_classes, D, device=device, requires_grad=True)
                    bias    = torch.zeros(E, num_classes, device=device, requires_grad=True)
                
                    opt = torch.optim.SGD([
                        {"params": [weights], "weight_decay": wd},
                        {"params": [bias], "weight_decay": 0.0}
                    ],lr=lr)

                    for epoch in range(max_epoch):

                        #shuffle support set for each episode
                        perm = torch.randperm(support_x.size(1))
                        support_x, support_y = support_x[:, perm], support_y[:, perm]
                        train_loss = torch.zeros(E, requires_grad=False, device=device)
                        for i in range(0, support_x.size(1), B): 
                            
                            opt.zero_grad()
                            batch_x = support_x[:, i:i+B]  # [E, B, D]
                            batch_y = support_y[:, i:i+B]  # [E, B]
                            current_B = batch_x.size(1)

                            # ---- TRAIN on support ----
                            logits = torch.einsum("bsd,bcd->bsc", batch_x, weights) + bias.unsqueeze(1)
                            loss = F.cross_entropy(
                                logits.view(E * current_B, num_classes),
                                batch_y.reshape(E * current_B),
                                reduction="none"
                            ).view(E, current_B)
                            episode_loss = loss.mean(dim=1)  # [E]
                            final_loss = episode_loss.sum()

                            
                            final_loss.backward()
                            opt.step()
                            train_loss += episode_loss

                        if tb_logger is not None:
                            tb_logger.add_scalar(
                                f"linear_probe_loss/{shots}_shot{num_classes}_way_loss_lr{lr}_wd{wd}_b{B}/train",
                                train_loss[0].item(),
                                epoch
                            )

                        
                        with torch.no_grad():
                            val_loss = torch.zeros(E, requires_grad=False, device=device)
                            for i in range(0, support_val_x.size(1), B):  # support batch size of 16

                                batch_x = support_val_x[:, i:i+B]  # [E, 16, D]
                                batch_y = support_val_y[:, i:i+B]  # [E, 16]
                                current_B = batch_x.size(1)

                                # ---- TRAIN on support ----
                                logits = torch.einsum("bsd,bcd->bsc", batch_x, weights.detach()) + bias.detach().unsqueeze(1)
                            
                                loss = F.cross_entropy(
                                    logits.view(E * current_B, num_classes),
                                    batch_y.reshape(E * current_B),
                                    reduction="none"
                                ).view(E, current_B)

                                episode_val_loss = loss.mean(dim=1)  # [E]
                                val_loss += episode_val_loss
                                
                            if tb_logger is not None:
                                tb_logger.add_scalar(
                                    f"linear_probe_loss/{shots}_shot{num_classes}_way_loss_lr{lr}_wd{wd}_b{B}/val",
                                    val_loss[0].item(),
                                    epoch
                                    )
                                
                            for i in range(E):
                                if val_loss[i].item() < best_val_loss[i].item():
                                    best_val_loss[i] = val_loss[i].item()
                                    best_params[i] = (lr, wd, max_epoch, B, epoch)

                                    best_weights[i] = weights[i]
                                    best_bias[i] = bias[i]


    features = query_x.to(device)   
    labels = query_y.to(device)       
    logits_q = torch.einsum("bsd,bcd->bsc", features, best_weights) + best_bias.unsqueeze(1)
    preds = logits_q.argmax(dim=-1)


    accuracy = (preds == labels).float().mean(dim=1)  # per episode

    print(f"Average Accuracy Shots: {shots} across {E} episodes: "
        f"{accuracy.mean().item()}, std: {accuracy.std().item()}")

   
    for i in range(3):
        lr, wd, max_epoch, B, epoch = best_params[i]
        print(f"Best params for Shots: {shots}, episode {i}: LR: {lr}, WD: {wd}, Epoch: {epoch}, Batch Size: {B}, Val Loss: {best_val_loss[i].item()}, Val Acc: {accuracy[i].item()}")
    return accuracy, preds



def run_linear_probe(model,linear_probe_cfg, features_dict,dataset, is_eval, return_best=False):
    try:
        tb = model.logger.experiment
    except Exception as e:
        print(f"Could not get TensorBoard logger from model. Exception: {e}")
        tb = None

    for n_way in linear_probe_cfg["n_way"]:
        for shots in linear_probe_cfg["shots"]:
            episode_ds = FewShotDataset(
                n_way=n_way,
                features_dict=features_dict,
                dataset=dataset,
                k_shot=shots,
                k_validation_shots=linear_probe_cfg["validation_shots"],
                q_queries=linear_probe_cfg["queries"],
                total_episodes=linear_probe_cfg["episodes"],
            )

            episode_loader = DataLoader(
                episode_ds,
                batch_size=linear_probe_cfg["episodes_in_parallel"],
                collate_fn=episodic_collate,
                num_workers=0,
                pin_memory=True,
            )

            with torch.enable_grad():
                accuracies = []
                preds_list = []
                for episode_batch in episode_loader:
                    batch_accuracies, batch_preds = batched_linear_probe(
                        episodes=episode_batch,
                        batch_size_list = linear_probe_cfg["batch_size"],
                        num_classes=n_way,
                        device=model.device,
                        tb_logger=tb,
                        shots=shots,
                        lr_list=linear_probe_cfg["lr"],
                        wd_list=linear_probe_cfg["wd"],
                        epochs=linear_probe_cfg["epochs"],
                    )
                    accuracies.append(batch_accuracies)
                    preds_list.append(batch_preds)
                accuracies = torch.cat(accuracies, dim=0)
                preds = torch.stack(preds_list)
                if model.trainer.world_size > 1:
                    accuracies = model.all_gather(accuracies)
                    accuracies = accuracies.reshape(-1, *accuracies.shape[2:])
                acc_mean = accuracies.mean().item()
                acc_std = accuracies.std().item()
                ci95 = 1.96 * acc_std / math.sqrt(linear_probe_cfg["episodes"] * model.trainer.world_size)

                if return_best:
                    return preds
                if is_eval:  # evaluating models, show shot curve
                    tb.add_scalar(f"linear_probe/{n_way}_nway_shots_vs_acc_mean", acc_mean, shots)
                    tb.add_scalar(f"linear_probe/{n_way}_nway_shots_vs_acc_std", acc_std, shots)
                    tb.add_scalar(f"linear_probe/{n_way}_nway_shots_vs_acc_ci95", ci95, shots)
                else:  # model is training, log val progress
                    model.log(f"linear_probe/val_set/mean/shots_{shots}", acc_mean, prog_bar=True)
                    model.log(f"linear_probe/val_set/std/shots_{shots}", acc_std, prog_bar=True)
                    model.log(f'linear_probe/val_set/ci95/shots_{shots}', ci95, prog_bar=True)





