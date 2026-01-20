from time import time
from functools import reduce
import uuid
from tqdm import tqdm
import os

from clearml import Task, Logger
from omegaconf import OmegaConf
import hydra

import numpy as np
import torch
from torch.utils.data import DataLoader

from model import SASRec
from data import get_dataset, data_to_sequences, SequentialDataset
from utils import topn_recommendations, downvote_seen_items
from eval_utils import model_evaluate, sasrec_model_scoring, get_test_scores, evaluate_embeddings, get_popularity_buckets, plot_user_item_relation
from train import set_worker_random_state, prepare_sasrec_model


@hydra.main(version_base=None, config_path="configs", config_name="train")
def main(config):
    
    print(OmegaConf.to_yaml(config))
    
    if hasattr(config, 'cuda_visible_devices'):
        os.environ['CUDA_VISIBLE_DEVICES'] = str(config.cuda_visible_devices)
    
    if hasattr(config, 'project_name'):
        Task.set_random_seed(config.trainer_params.seed)
        task = Task.init(project_name=config.project_name, task_name=config.task_name,
                        reuse_last_task_id=False)
        task.connect(OmegaConf.to_container(config))
    else:
        task = None
        
    if task:
        log = Logger.current_logger()
    else:
        task = None
        log = None
        
    base_config = dict(
        num_epochs = config.trainer_params.num_epochs,
        maxlen = config.model_params.maxlen,
        hidden_units = config.model_params.hidden_units,
        dropout_rate = config.model_params.dropout_rate,
        num_blocks = config.model_params.num_blocks,
        num_heads = config.model_params.num_heads,
        batch_size = config.dataloader.batch_size,
        learning_rate = config.trainer_params.learning_rate,
        fwd_type = config.model_params.fwd_type,
        l2_emb = 0,
        n_neg_samples = config.dataloader.n_neg_samples,
        manual_seed = config.trainer_params.seed,
        sampler_seed = config.trainer_params.seed,
        sampling = config.model_params.sampling,
        patience = config.trainer_params.patience,
        skip_epochs = config.trainer_params.skip_epochs,
        augmentations = config.dataloader.augmentations,
        ssl = config.model_params.get("ssl", None)
    )
    
    if config.model_params.fwd_type == 'gbce':
        base_config['gbce_t'] = config.model_params.gbce_t
        
    if config.model_params.fwd_type == 'sce':
        base_config['n_buckets'] = config.model_params.n_buckets
        base_config['bucket_size_x'] = config.model_params.bucket_size_x
        base_config['bucket_size_y'] = config.model_params.bucket_size_y
        base_config['mix_x'] = config.model_params.mix_x

    device = 'cuda'
    training, data_description, _, testset_valid, testset_, holdout_valid, holdout_ = get_dataset(path=config.data_path, splitting=config.splitting)

    if task:
        task.connect(base_config)

    model, sampler, n_batches, optimizer = prepare_sasrec_model(base_config, training, data_description, device)

    checkpt_path = os.path.join('./checkpt', f'{uuid.uuid4().hex}.chkpt')
    os.makedirs('./checkpt', exist_ok=True)

    print("Stage 1: SSL Pretrain")
    train_ssl(model, sampler, optimizer, config.trainer_params.num_epochs, testset_valid, holdout_valid, 
              data_description, base_config, device, checkpt_path, log)
    
    print("Stage 2: Next-item training")
    base_config['ssl'] = None
    model.ssl_config = None
    optimizer = torch.optim.Adam(model.parameters(), lr=base_config['learning_rate'], betas=(0.9, 0.98))
    
    train_next_item(model, sampler, optimizer, config.trainer_params.num_epochs, testset_valid, holdout_valid,
                   data_description, base_config, device, checkpt_path, log)

    model.load_state_dict(torch.load(checkpt_path))
    os.remove(checkpt_path)

    print("Finished training!")
    item_buckets = get_popularity_buckets(training, data_description)

    print("GET test scores!")
    test_scores, test_logits = get_test_scores(model, data_description, testset_, holdout_, item_buckets, device)
    test_scores_meta = reduce(lambda s, metric_name: s + f'\n{metric_name}:{test_scores[metric_name]:.3g}', test_scores.keys(), '')
    
    print("Evaluate embeddings!")
    embedding_artefacts = evaluate_embeddings(model, testset_, data_description, device)
    print("Plot user-item relation!")
    user_item_rel_image = plot_user_item_relation(embedding_artefacts["embeddings"], embedding_artefacts["item_embeddings"], 
                                                  holdout_, data_description, neg_samples=300, num_users=30, seed=config.trainer_params.seed)
    print(test_scores_meta)

    print(f'METRICS HR@1: {test_scores["hr@1"]:.3g}, HR@5: {test_scores["hr@5"]:.3g}, NDCG@10: {test_scores["ndcg@10"]:.3g} NDCG@20: {test_scores["ndcg@20"]:.3g}')
            
    if task:
        for metric_name, metric_value in test_scores.items():
            log.report_single_value(name=f'test_{metric_name}', value=round(metric_value, 4))
        
        print("Sending uploading artefacts!")
        task.upload_artifact(name='singular_values_seq', artifact_object=embedding_artefacts["seq_singular_values"], wait_on_upload=True)
        task.upload_artifact(name='singular_values_logits', artifact_object=embedding_artefacts["logits_singular_values"], wait_on_upload=True)
        task.upload_artifact(name='embeddings_seq', artifact_object=embedding_artefacts["embeddings"], wait_on_upload=True)
        task.upload_artifact(name='embeddings_item', artifact_object=embedding_artefacts["item_embeddings"], wait_on_upload=True)
        task.upload_artifact(name='holdout_test', artifact_object=holdout_, wait_on_upload=True)
        print("All done!")

        task.close()


def train_ssl(model, sampler, optimizer, num_epochs, testset_valid, holdout_valid, 
              data_description, config, device, checkpt_path, log):
    best_ndcg = 0
    wait = 0
    pad_token = model.pad_token
    
    for epoch in tqdm(range(num_epochs)):
        model.train()
        losses = []
        
        for _, *seq_data in sampler:
            seq, pos, neg, pos_seq_aug = (torch.tensor(np.array(x), device=device, dtype=torch.long) for x in seq_data)
            loss, _ = model(seq, pos, neg, pos_seq_aug)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        
        if epoch % config['skip_epochs'] == 0:
            val_scores = sasrec_model_scoring(model, testset_valid, data_description, device)
            downvote_seen_items(val_scores, testset_valid, data_description)
            val_recs = topn_recommendations(val_scores, topn=10)
            val_metrics = model_evaluate(val_recs, holdout_valid, data_description)
            ndcg_ = val_metrics['ndcg@10']
            
            if log and (epoch % 5 == 0):
                log.report_scalar("SSL_Loss", series='Val', iteration=epoch, value=np.mean(losses))
                log.report_scalar("SSL_NDCG", series='Val', iteration=epoch, value=ndcg_)
            
            if ndcg_ > best_ndcg:
                best_ndcg = ndcg_
                torch.save(model.state_dict(), checkpt_path)
                wait = 0
            elif wait < config['patience'] // config['skip_epochs'] + 1:
                wait += 1
            else:
                break
    
    model.load_state_dict(torch.load(checkpt_path))


def train_next_item(model, sampler, optimizer, num_epochs, testset_valid, holdout_valid,
                   data_description, config, device, checkpt_path, log):
    best_ndcg = 0
    wait = 0
    pad_token = model.pad_token
    
    for epoch in tqdm(range(num_epochs)):
        model.train()
        losses = []
        
        for _, *seq_data in sampler:
            seq, pos, neg, pos_seq_aug = (torch.tensor(np.array(x), device=device, dtype=torch.long) for x in seq_data)
            loss, _ = model(seq, pos, neg, pos_seq_aug)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        
        if epoch % config['skip_epochs'] == 0:
            val_scores = sasrec_model_scoring(model, testset_valid, data_description, device)
            downvote_seen_items(val_scores, testset_valid, data_description)
            val_recs = topn_recommendations(val_scores, topn=10)
            val_metrics = model_evaluate(val_recs, holdout_valid, data_description)
            ndcg_ = val_metrics['ndcg@10']
            
            if log and (epoch % 5 == 0):
                log.report_scalar("NextItem_Loss", series='Val', iteration=epoch, value=np.mean(losses))
                log.report_scalar("NextItem_NDCG", series='Val', iteration=epoch, value=ndcg_)
            
            if ndcg_ > best_ndcg:
                best_ndcg = ndcg_
                torch.save(model.state_dict(), checkpt_path)
                wait = 0
            elif wait < config['patience'] // config['skip_epochs'] + 1:
                wait += 1
            else:
                break


if __name__ == "__main__":
    main()
