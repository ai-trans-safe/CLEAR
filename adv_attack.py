import os
import copy
import argparse
import numpy as np
import random
import sys
import time
import shutil
from importlib import import_module
from numbers import Number

import pandas as pd
from tqdm import trange, tqdm
import torch
from torch.utils.data import Sampler, DataLoader
from utils import gpu, to_long, Optimizer, StepLR
from torch import Tensor, nn

from utils import Logger, load_pretrain
from torch.autograd import Variable

import torch.optim as optim
import itertools

import math

from attack_traj import PGD

import matplotlib.pyplot as plt
from shapely.geometry import Polygon, Point, LineString, MultiLineString
from shapely.affinity import rotate, translate
from argoverse_loader_v2 import GraphData
from torch_geometric.loader.dataloader import Collater
from torch.utils.tensorboard import SummaryWriter
writer = SummaryWriter(log_dir='./logs')

root_path = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, root_path)

parser = argparse.ArgumentParser(description="Fuse Detection in Pytorch")
parser.add_argument(
    "-m", "--model", default="model", type=str, metavar="MODEL", help="model name"
)
parser.add_argument("--eval", action="store_true")
parser.add_argument(
    "--resume", default="", type=str, metavar="RESUME", help="checkpoint path"
)
parser.add_argument(
    "--weight", default="", type=str, metavar="WEIGHT", help="checkpoint path"
)

parser.add_argument(
    "--att_pattern", default="", type=str, metavar="ATT_PATTERN", help="attack patterns: lat, ade, lon"
)

epsilon = np.finfo(float).eps

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')  # the original is cuda:0


def _get_optimizers(Q, P, D_cat, D_gauss, D_agg, net, lr):
    '''
    Set and return all relevant optimizers needed for the training process.
    '''

    decay = 0.5
    auto_encoder_lr = lr[0]
    generator_lr = lr[1]
    discriminator_lr = lr[2]
    classifier_lr = lr[3]
    agg_lr = lr[4]
    # Set optimizators
    auto_encoder_optim = optim.Adam(itertools.chain(net.parameters(), Q.parameters(), P.parameters()),
                                    lr=auto_encoder_lr)
    # auto_encoder_optim = optim.Adam(itertools.chain(Q.parameters(), P.parameters()), lr=auto_encoder_lr)
    P_optim = optim.Adam(P.parameters(), lr=auto_encoder_lr)
    Q_optim = optim.Adam(Q.parameters(), lr=auto_encoder_lr)
    G_optim = optim.Adam(Q.parameters(), lr=generator_lr)
    D_optim = optim.Adam(itertools.chain(D_gauss.parameters(), D_cat.parameters(), D_agg.parameters()),
                         lr=discriminator_lr)

    classifier_optim = optim.Adam(Q.parameters(), lr=classifier_lr)

    agg_optim = optim.Adam(Q.parameters(), lr=agg_lr)
    optimizers = auto_encoder_optim, G_optim, D_optim, classifier_optim, P_optim, Q_optim, agg_optim

    return optimizers


def zero_grad_all(*models):
    [m.zero_grad() for m in models]


def main():
    seed = 6
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    # Import all settings for experiment.
    args = parser.parse_args()
    model = import_module(args.model)
    config, Dataset, collate_fn, net, loss, class_loss, agg_loss, aae_encoder, aae_decoder, D_cat, D_gauss, D_agg, net_attack, enc_attack, dec_attack, tnt_model = model.get_model()
    # mode = args.modes
    att_pattern = args.att_pattern

    encoder_model = 'encoder'
    decoder_model = 'decoder'

    if args.resume or args.weight:
        ckpt_path = args.resume or args.weight
        if not os.path.isabs(ckpt_path):
            ckpt_path = os.path.join(config["save_dir"], ckpt_path)
        ckpt = torch.load(ckpt_path, map_location=lambda storage, loc: storage)
        load_pretrain(net, ckpt["state_dict"])

        aae_encoder.load_state_dict(
            torch.load(os.path.join(config["save_dir"], encoder_model)))  # 10.0 #encoder_mix127.00000000072525
        aae_decoder.load_state_dict(torch.load(os.path.join(config["save_dir"], decoder_model)))

        D_cat.load_state_dict(torch.load(os.path.join(config["save_dir"], 'D_cat_mix')))
        D_gauss.load_state_dict(torch.load(os.path.join(config["save_dir"], 'D_gauss_mix')))
        D_agg.load_state_dict(torch.load(os.path.join(config["save_dir"], 'D_agg_mix')))

        defense_ckpt_path = os.path.join(config["save_dir"], ckpt_path)
        defense_ckpt = torch.load(defense_ckpt_path, map_location=lambda storage, loc: storage)
        load_pretrain(net_attack, defense_ckpt["state_dict"])
        enc_attack.load_state_dict(torch.load(os.path.join(config["save_dir"], encoder_model)))
        dec_attack.load_state_dict(torch.load(os.path.join(config["save_dir"], decoder_model)))

        models = [net, aae_encoder, aae_decoder, net_attack, enc_attack, dec_attack, D_cat, D_gauss, D_agg, tnt_model]
        # aae_sampler.load_state_dict(torch.load(os.path.join(config["save_dir"], 'aae_sampler_mix')))
        if args.resume:
            config["epoch"] = ckpt["epoch"]
            # opt.load_state_dict(ckpt["opt_state"])
    else:
        models = [net, aae_encoder, aae_decoder, net_attack, enc_attack, dec_attack, D_cat, D_gauss, D_agg, tnt_model]

    if args.eval:
        # Data loader for evaluation
        dataset = Dataset(config["val_split"], config, train=False)

        val_loader = DataLoader(
            dataset,
            batch_size=config["val_batch_size"],
            num_workers=config["val_workers"],
            # sampler=val_sampler,
            shuffle=False,  # True,
            collate_fn=collate_fn,
            pin_memory=True,
        )

        val(config, val_loader, net, aae_encoder, aae_decoder)
        return

    # Create log and copy all code
    save_dir = config["save_dir"]
    log = os.path.join(save_dir, "log")
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    sys.stdout = Logger(log)

    src_dirs = [root_path]
    dst_dirs = [os.path.join(save_dir, "files")]
    for src_dir, dst_dir in zip(src_dirs, dst_dirs):
        files = [f for f in os.listdir(src_dir) if f.endswith(".py")]
        if not os.path.exists(dst_dir):
            os.makedirs(dst_dir)
        for f in files:
            shutil.copy(os.path.join(src_dir, f), os.path.join(dst_dir, f))

    # Data loader for training
    dataset = Dataset(config["train_split"], config, train=True)
    train_loader = DataLoader(
        dataset,
        batch_size=32,  # config["batch_size"],
        num_workers=config["workers"],
        shuffle=True,
        collate_fn=collate_fn,
        pin_memory=True,
        worker_init_fn=worker_init_fn,
        drop_last=True,
    )

    # Data loader for evaluation
    dataset = Dataset(config["val_split"], config, train=False)
    val_loader = DataLoader(
        dataset,
        batch_size=config["val_batch_size"],
        num_workers=config["val_workers"],
        shuffle=True,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    traj_lens = []
    valid_lens = []
    candidate_lens = []
    for raw_path in tqdm(train_loader.dataset.inMem.raw_paths, desc="Loading Raw Data..."):
        raw_data = pd.read_pickle(raw_path)

        # statistics
        traj_num = raw_data['feats'].values[0].shape[0]
        traj_lens.append(traj_num)

        lane_num = raw_data['graph'].values[0]['lane_idcs'].max() + 1
        valid_lens.append(traj_num + lane_num)

        candidate_num = raw_data['tar_candts'].values[0].shape[0]
        candidate_lens.append(candidate_num)
    num_valid_len_max = np.max(valid_lens)
    num_candidate_max = np.max(candidate_lens)
    coll_fn = Collater(train_loader.dataset.inMem)
    print("\n[Argoverse]: The maximum of valid length is {}.".format(num_valid_len_max))
    print("[Argoverse]: The maximum of no. of candidates is {}.".format(num_candidate_max))
    epoch = config["epoch"]

    remaining_epochs = int(np.ceil(config["num_epochs"] - epoch))
    mean = 1.32  # 1.2
    std = 0.952  # 0.6
    decay = 1
    for i in range(remaining_epochs):
        print('epoch', i)
        if i > 0 and i % 5 == 0:
            decay = decay * 0.5
        train(epoch + i, config, train_loader, models, loss, class_loss, agg_loss, val_loader, mean, std, decay,
              att_pattern, traj_lens, valid_lens, candidate_lens, num_valid_len_max, num_candidate_max, coll_fn)


def worker_init_fn(pid):
    np_seed = int(pid)
    np.random.seed(np_seed)
    random_seed = np.random.randint(2 ** 32 - 1)
    random.seed(random_seed)


def sample_categorical(batch_size, n_classes=3, p=None):
    '''
     Sample from a categorical distribution
     of size batch_size and # of classes n_classes
     In case stated, a sampling probability given by p is used.
     return: torch.autograd.Variable with the sample
    '''

    cat = np.random.choice(range(n_classes), size=batch_size, p=p)
    cat = np.eye(n_classes)[cat].astype('float32')
    cat = torch.from_numpy(cat)
    return Variable(cat)

def custom_loss(tnt_out, centroid, gt_pred, alpha=0.5):
    """
    tnt_out: Tensor of shape (1, 6, 30, 2) - 6 predicted trajectories, each with 30 points.
    centroid: ndarray of shape (2,) - The centroid of the region of interest.
    gt_pred: Tensor of shape (1, 30, 2) - The ground truth trajectory.
    alpha: Weight to balance between centroid proximity and trajectory similarity.
    """
    # Convert centroid to tensor
    centroid = torch.tensor(centroid, dtype=torch.float32)
    gt_pred = torch.from_numpy(gt_pred)
    # Initialize loss
    total_loss = 0.0

    # Loop over each predicted trajectory
    for i in range(tnt_out.shape[1]):
        pred_trajectory = tnt_out[0, i].detach().cpu()  # Shape (30, 2)

        # 1. Centroid proximity loss
        centroid_loss = torch.mean(torch.norm(pred_trajectory - centroid, dim=1))

        # 2. Trajectory similarity loss
        similarity_loss = torch.mean((pred_trajectory - gt_pred[0]) ** 2)

        # Combine the losses
        combined_loss = alpha * centroid_loss + (1 - alpha) * similarity_loss

        # Accumulate the total loss
        total_loss += combined_loss

    # Average the loss over the number of trajectories
    total_loss /= tnt_out.shape[1]

    return total_loss

def calculate_centroid_of_intersection(trajs, orig, candts, rot, width, vis=False):
    traj_0 = trajs[0]
    traj_1 = trajs[1]

    # 找到 orig 在 traj_0 里的最近索引
    idx = np.linalg.norm(traj_0 - orig, axis=1).argmin()
    candts = [(candt - orig).T for candt in candts]

    traj_0 = np.matmul(rot, (traj_0 - orig).T).T
    traj_1 = np.matmul(rot, (traj_1 - orig).T).T
    orig = np.matmul(rot - rot, orig.T)
    # 计算攻击车辆和自动驾驶车辆的方向向量
    if idx > 0:
        attack_direction = traj_0[idx] - traj_0[idx - 1]
        autonomous_direction = traj_1[idx] - traj_1[idx - 1]
    else:
        attack_direction = np.array([1, 0])  # 默认朝向 x 轴
        autonomous_direction = np.array([1, 0])

    # 计算旋转角度（弧度）
    attack_angle = np.arctan2(attack_direction[1], attack_direction[0])
    autonomous_angle = np.arctan2(autonomous_direction[1], autonomous_direction[0])

    # 在 traj_1 里找到对应的自动驾驶车辆坐标
    current_pos_in_traj1 = traj_1[idx]

    # 计算速度（避免索引越界）
    speed_attack = np.linalg.norm(traj_0[idx] - traj_0[idx - 1]) / 0.2 if idx > 0 else 0
    speed_autonomous = np.linalg.norm(traj_1[idx] - traj_1[idx - 1]) / 0.2 if idx > 0 else 0

    # 生成两个扇形
    angle_range = (-10, 10)
    fan_attack = create_fan_shape(orig, angle_range, speed_attack * 6, attack_angle)
    fan_autonomous = create_fan_shape(current_pos_in_traj1, angle_range, speed_autonomous, autonomous_angle)

    # 生成车道区域
    lane_polygons = [create_lane_polygon(center, width) for center in candts]

    # 计算扇形和车道的交集
    intersection_polygons = []
    for lane_polygon in lane_polygons:
        intersection = fan_attack.intersection(lane_polygon).union(fan_autonomous.intersection(lane_polygon))
        if intersection.is_valid and not intersection.is_empty:
            intersection_polygons.append(intersection)

    # 计算交集区域的质心
    centroids = [polygon.centroid for polygon in intersection_polygons if not polygon.is_empty]
    centroid_of_intersection = np.mean([c.coords[0] for c in centroids], axis=0) if centroids else None

    # 可视化
    if vis:
        plot_visualization(traj_0, traj_1, fan_attack, fan_autonomous, lane_polygons, intersection_polygons, orig,
                           current_pos_in_traj1)

    return centroid_of_intersection


def create_fan_shape(center, angle_range, radius, rotation_angle):
    """ 生成旋转变换后的扇形区域 """
    num_points = 30  # 扇形边界的采样点数

    # 计算新的扇形角度范围
    start_angle = rotation_angle + np.radians(angle_range[0])  # 旋转后的起始角度
    end_angle = rotation_angle + np.radians(angle_range[1])  # 旋转后的结束角度

    # 采样弧度范围内的点
    angles = np.linspace(start_angle, end_angle, num_points)

    points = [center]  # 先把中心点加入
    for angle in angles:
        x = center[0] + radius * np.cos(angle)
        y = center[1] + radius * np.sin(angle)
        points.append([x, y])

    points.append(center)  # 形成封闭区域
    return Polygon(points)


def create_lane_polygon(center, width):
    """ 生成车道多边形 """
    half_width = width / 2
    lane_left = [center[0] - half_width, center[1]]
    lane_right = [center[0] + half_width, center[1]]
    return Polygon([lane_left, center, lane_right])


def plot_visualization(traj_0, traj_1, fan_attack, fan_autonomous, lane_polygons, intersection_polygons, attack_pos,
                       autonomous_pos):
    """ 可视化：轨迹、扇形区域、车道区域、交集区域 """
    fig, ax = plt.subplots(figsize=(8, 6))

    # 画攻击车辆轨迹
    ax.plot(traj_0[:, 0], traj_0[:, 1], 'r-', linewidth=1.5, label="Attack Vehicle Trajectory")

    # 画自动驾驶车辆轨迹
    ax.plot(traj_1[:, 0], traj_1[:, 1], 'b-', linewidth=1.5, label="Autonomous Vehicle Trajectory")

    # 画攻击车辆扇形
    x, y = fan_attack.exterior.xy
    ax.fill(x, y, color="red", alpha=0.3, label="Attack Vehicle Influence Area")

    # 画自动驾驶车辆扇形
    x, y = fan_autonomous.exterior.xy
    ax.fill(x, y, color="orange", alpha=0.3, label="Autonomous Vehicle Influence Area")

    # 画车道区域
    for lane_polygon in lane_polygons:
        x, y = lane_polygon.exterior.xy
        ax.fill(x, y, color="blue", alpha=0.2)

    # for cand in candts:
    #     x, y = cand
    #     ax.scatter(x, y, c="black")

    # 画交集区域
    for intersection in intersection_polygons:
        if isinstance(intersection, Polygon):  # 普通多边形
            x, y = intersection.exterior.xy
            ax.fill(x, y, color="green", alpha=0.5, label="Intersection Area")
        elif isinstance(intersection, LineString):  # 线段
            x, y = intersection.xy
            ax.plot(x, y, color="green", linewidth=2, label="Intersection Line")
        elif isinstance(intersection, MultiLineString):  # 多线段
            for line in intersection.geoms:  # 遍历每个 LineString
                x, y = line.xy
                ax.plot(x, y, color="green", linewidth=2, label="Intersection Multi-Line")

    # 画攻击车辆当前位置
    ax.plot(attack_pos[0], attack_pos[1], 'ro', markersize=8, label="Attack Vehicle")

    # 画自动驾驶车辆当前位置
    ax.plot(autonomous_pos[0], autonomous_pos[1], 'bo', markersize=8, label="Autonomous Vehicle")

    # 设置标题、坐标轴、图例
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_title('Vehicle Trajectories and Influence Areas')
    ax.legend()
    plt.show()


def train(epoch, config, train_loader, models, loss, class_loss, agg_loss, val_loader,
          mean, std, decay, att_pattern, traj_lens, valid_lens, candidate_lens,
          num_valid_len_max, num_candidate_max, coll_fn):
    # train_loader.sampler.set_epoch(int(epoch))
    print("Training")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')  # the original is cuda:0
    # device = 'cuda:0'
    net, aae_encoder, aae_decoder, net_attack, enc_attack, dec_attack, D_cat, D_gauss, D_agg, tnt_model = models

    net_attack.eval()
    enc_attack.eval()
    dec_attack.eval()

    tnt_model.eval()

    net.train()
    aae_encoder.train()
    aae_decoder.train()

    net_attack = net_attack.to(device)
    enc_attack = enc_attack.to(device)
    dec_attack = dec_attack.to(device)

    aae_encoder = aae_encoder.to(device)
    aae_decoder = aae_decoder.to(device)
    D_cat = D_cat.to(device)
    D_gauss = D_gauss.to(device)
    D_agg = D_agg.to(device)

    num_batches = len(train_loader)
    epoch_per_batch = 1.0 / num_batches
    save_iters = int(np.ceil(config["save_freq"] * num_batches))
    display_iters = int(
        config["display_iters"] / (config["batch_size"])
    )
    val_iters = int(config["val_iters"] / (config["batch_size"]))

    start_time = time.time()
    metrics = dict()

    z_dim = 6

    lr = [decay * 5e-4, decay * 5e-6, decay * 5e-6, decay * 1e-5, decay * 1e-5]
    optimizers = _get_optimizers(aae_encoder, aae_decoder, D_cat, D_gauss, D_agg, net, lr)
    auto_encoder_optim, G_optim, D_optim, classifier_optim, P_optim, Q_optim, agg_optim = optimizers

    agg_val = torch.tensor([1.2]).to(device)

    mu = math.log(mean) - math.log(1 + pow(std, 2) / pow(mean, 2)) / 2
    sigma = math.sqrt(math.log(1 + pow(std, 2) / pow(mean, 2)))
    # print(mu,"mu")
    # print(sigma, "sigma")
    log_normal = torch.distributions.log_normal.LogNormal(mu, sigma, validate_args=None)

    # val(config, val_loader, net, aae_encoder, aae_decoder)
    w_decay = 1
    decay_rate = 0.8
    mix_index = 0
    iterations = 2000
    pbar = trange(iterations, unit="samples")
    for i, (data, data_adv_graph, data_adv_raw) in enumerate(train_loader):
        # data是原始数据，给AAE用，data_adv_graph给TNT用，data_adv_raw，提取这个是为了不用data，希望他能够和GraphData直接对应

        epoch += epoch_per_batch
        data = dict(data)
        # tnt_out = tnt_model(data_adv_graph)
        # tnt_out = tnt_model.inference(data_adv_graph.to(tnt_model.device))
        centroid = calculate_centroid_of_intersection(data_adv_raw['trajs'].iloc[0], data_adv_raw['orig'].iloc[0],
                                                      data_adv_raw['tar_candts'].iloc[0] + data_adv_raw['orig'].iloc[0],
                                                       data_adv_raw['rot'].iloc[0], 3, False)
        if centroid is None:
            centroid = data_adv_raw['gt_preds'].iloc[0][0,-1]
        # print(i)
        pbar.update(1)
        pbar.set_description(f"Training process")

        zero_grad_all(net, aae_decoder, aae_encoder, D_cat, D_gauss)
        actors, actor_idcs, actor_ctrs = net(data)

        latent = aae_encoder(actors)

        decoder_out = aae_decoder(latent, actor_idcs, actor_ctrs, actors)

        # 这两个好说
        rot, orig = gpu(data["rot"]), gpu(data["orig"])
        for i in range(len(decoder_out["reg"])):
            decoder_out['reg'][i] = torch.matmul(decoder_out['reg'][i], rot[i]) + orig[i].view(
                1, 1, 1, -1
            )

        # update regression loss
        loss_out = loss(decoder_out, data)
        adv_traj = decoder_out["reg"]
        adv_traj = torch.cat([x for x in adv_traj], 0)
        adv_traj = adv_traj[0][0]
        data_adv_raw['trajs'][0][0][:20] = adv_traj.detach().cpu().numpy()

        # input data
        x, cluster, edge_index, identifier = train_loader.dataset.inMem._get_x(data_adv_raw)
        y = train_loader.dataset.inMem._get_y(data_adv_raw)
        path = train_loader.dataset.inMem.raw_paths[0].rsplit("_", 1)[0] + "_{}.pkl".format(int(data_adv_raw['seq_id'].iloc[0]))
        ind = train_loader.dataset.inMem.raw_paths.index(path)
        graph_input = GraphData(
            x=torch.from_numpy(x).float(),
            y=torch.from_numpy(y).float(),
            cluster=torch.from_numpy(cluster).short(),
            edge_index=torch.from_numpy(edge_index).long(),
            identifier=torch.from_numpy(identifier).float(),  # the identify embedding of global graph completion

            traj_len=torch.tensor([traj_lens[ind]]).int(),  # number of traj polyline
            valid_len=torch.tensor([valid_lens[ind]]).int(),  # number of valid polyline
            time_step_len=torch.tensor([num_valid_len_max]).int(),  # the maximum of no. of polyline

            candidate_len_max=torch.tensor([num_candidate_max]).int(),
            candidate_mask=[],
            candidate=torch.from_numpy(data_adv_raw['tar_candts'].values[0]).float(),
            candidate_gt=torch.from_numpy(data_adv_raw['gt_candts'].values[0]).bool(),
            offset_gt=torch.from_numpy(data_adv_raw['gt_tar_offset'].values[0]).float(),
            target_gt=torch.from_numpy(data_adv_raw['gt_preds'].values[0][0][-1, :]).float(),

            orig=torch.from_numpy(data_adv_raw['orig'].values[0]).float().unsqueeze(0),
            rot=torch.from_numpy(data_adv_raw['rot'].values[0]).float().unsqueeze(0),
            seq_id=torch.tensor([int(data_adv_raw['seq_id'])]).int()
        )
        feature_len = graph_input.x.shape[1]
        index_to_pad = graph_input.time_step_len[0].item()
        valid_len = graph_input.valid_len[0].item()

        # pad feature with zero nodes
        graph_input.x = torch.cat([graph_input.x, torch.zeros((index_to_pad - valid_len, feature_len), dtype=graph_input.x.dtype)])
        graph_input.cluster = torch.cat([graph_input.cluster, torch.arange(valid_len, index_to_pad, dtype=graph_input.cluster.dtype)]).long()
        graph_input.identifier = torch.cat(
            [graph_input.identifier, torch.zeros((index_to_pad - valid_len, 2), dtype=graph_input.identifier.dtype)])

        # pad candidate and candidate_gt
        num_cand_max = graph_input.candidate_len_max[0].item()
        graph_input.candidate_mask = torch.cat([torch.ones((len(graph_input.candidate), 1)),
                                         torch.zeros((num_cand_max - len(graph_input.candidate), 1))])
        graph_input.candidate = torch.cat([graph_input.candidate[:, :2], torch.zeros((num_cand_max - len(graph_input.candidate), 2))])
        graph_input.candidate_gt = torch.cat([graph_input.candidate_gt,
                                       torch.zeros((num_cand_max - len(graph_input.candidate_gt), 1),
                                                   dtype=graph_input.candidate_gt.dtype)])

        assert graph_input.cluster.shape[0] == graph_input.x.shape[0], "[ERROR]: Loader error!"
        graph_input.city = data_adv_graph[0].city
        graph_input = coll_fn([graph_input])
        tnt_out = tnt_model.inference(graph_input.to(tnt_model.device))
        loss_out['reg_loss'] = custom_loss(tnt_out, centroid, data_adv_raw['gt_preds'].iloc[0][:1])


        loss_all = loss_out["loss"] + loss_out['reg_loss']
        loss_all = loss_all * w_decay
        loss_all.backward()
        auto_encoder_optim.step()
        writer.add_scalar('loss', loss_all.item(), i)
        writer.add_scalar('reg_loss', loss_out['reg_loss'].item(), i)

        # update latent loss
        zero_grad_all(net, aae_decoder, aae_encoder, D_cat, D_gauss)
        actors, actor_idcs, actor_ctrs = net(data)
        latent = aae_encoder(actors)

        decoder_out = aae_decoder(latent, actor_idcs, actor_ctrs, actors)

        latent = decoder_out['latent']
        latent_agg = latent[:, 0, -1:]
        latent_cat = latent[:, 0, :3]
        # longitudinal
        agg_loss_value, temp_val = agg_loss(latent_agg, actor_ctrs, data, mean, std)
        agg_val = torch.cat([agg_val, temp_val])

        # lateral
        class_loss_val = class_loss(latent_cat, data)
        semi_loss = agg_loss_value + class_loss_val * 5
        semi_loss.backward()
        agg_optim.step()

        zero_grad_all(net, aae_decoder, aae_encoder, D_cat, D_gauss)

        #######################
        # Discriminator phase
        #######################
        actors, actor_idcs, actor_ctrs = net(data)
        actor_length = actors.size()[0]
        aae_encoder.eval()
        z_real_cat = sample_categorical(actor_length * 6, n_classes=3)
        z_real_gauss = Variable(torch.randn(actor_length * 6, z_dim))

        z_real_cat = z_real_cat.to(device)
        z_real_gauss = z_real_gauss.to(device)
        z_real_agg = log_normal.sample([actor_length * 6, 1]).to(device) - mean

        latent = aae_encoder(actors)
        z_fake_cat = latent[:, :, :3].view(actor_length * 6, 3)
        z_fake_gauss = latent[:, :, 3:-1].view(actor_length * 6, 6)
        z_fake_agg = latent[:, :, -1:].view(actor_length * 6, 1)

        D_real_cat = D_cat(z_real_cat)
        D_real_gauss = D_gauss(z_real_gauss)
        D_real_agg = D_agg(z_real_agg)
        D_fake_cat = D_cat(z_fake_cat)
        D_fake_gauss = D_gauss(z_fake_gauss)
        D_fake_agg = D_agg(z_fake_agg)

        D_loss_cat = - torch.mean(torch.log(D_real_cat + epsilon) + torch.log(1 - D_fake_cat + epsilon))
        D_loss_gauss = - torch.mean(torch.log(D_real_gauss + epsilon) + torch.log(1 - D_fake_gauss + epsilon))
        D_loss_agg = - torch.mean(torch.log(D_real_agg + epsilon) + torch.log(1 - D_fake_agg + epsilon))
        D_loss = D_loss_cat + D_loss_gauss + D_loss_agg
        D_loss = D_loss * w_decay
        D_loss.backward(retain_graph=True)
        D_optim.step()

        # Init gradients
        zero_grad_all(net, aae_decoder, aae_encoder, D_cat, D_gauss)
        #######################
        # Generator phase
        #######################
        aae_encoder.train()
        # actors, actor_idcs, actor_ctrs = net(data)

        latent = aae_encoder(actors)
        z_fake_cat = latent[:, :, :3].view(actor_length * 6, 3)
        z_fake_gauss = latent[:, :, 3:-1].view(actor_length * 6, 6)
        z_fake_agg = latent[:, :, -1:].view(actor_length * 6, 1)
        D_fake_cat = D_cat(z_fake_cat)
        D_fake_gauss = D_gauss(z_fake_gauss)
        D_fake_agg = D_agg(z_fake_agg)

        G_loss = - torch.mean(torch.log(D_fake_cat + epsilon)) - torch.mean(
            torch.log(D_fake_gauss + epsilon)) - torch.mean(torch.log(D_fake_agg + epsilon))
        G_loss = G_loss * w_decay
        G_loss.backward()
        G_optim.step()

        zero_grad_all(net, aae_decoder, aae_encoder, D_cat, D_gauss)

        if i and i % iterations == 0:
            epoch = i / iterations
            save_ckpt(net, config["save_dir"], epoch)
            aae_encoder.save(os.path.join(config["save_dir"], 'encoder_new_mse' + str(epoch)))
            aae_decoder.save(os.path.join(config["save_dir"], 'decoder_new_mse' + str(epoch)))
            D_cat.save(os.path.join(config["save_dir"], 'D_cat_mse'))
            D_gauss.save(os.path.join(config["save_dir"], 'D_gauss_mse'))
            D_agg.save(os.path.join(config["save_dir"], 'D_agg_mse'))

            w_decay = w_decay * decay_rate
            pbar.close()
            pbar = trange(iterations, unit="samples")

            val(config, val_loader, net, aae_encoder, aae_decoder)


def val(config, data_loader, net, aae_encoder, aae_decoder):
    print("start evaluation")
    net.eval()
    aae_encoder.eval()
    aae_decoder.eval()
    start_time = time.time()
    metrics = dict()
    pgd_attack = PGD(net, aae_encoder, aae_decoder, eps=0.3, alpha=0.01, steps=40, random_start=True)
    benign_err = []
    adv_err = []
    for i, data in enumerate(data_loader):
        data = dict(data)
        # with torch.no_grad():

        adv_traj, origin_traj, error, latent = pgd_attack(data)
        benign_err.append(error[0][0].tolist())
        adv_err.append(error[-1][0].tolist())

        if i > 0 and i % 300 == 0:
            mean_benign_err = np.mean(benign_err)
            mean_adv_err = np.mean(adv_err)
            print("Mean error for benign input: " + str(mean_benign_err) + '\n')
            print("Mean error for adv input: " + str(mean_adv_err))
            break

    net.train()
    aae_encoder.train()
    aae_decoder.train()


def save_ckpt(net, save_dir, epoch):
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    state_dict = net.state_dict()
    for key in state_dict.keys():
        state_dict[key] = state_dict[key].cpu()

    save_name = "netmodel_%3.3f.ckpt" % epoch
    torch.save(
        {"epoch": epoch, "state_dict": state_dict},
        # {"epoch": epoch, "state_dict": state_dict, "opt_state": opt.state_dict()},
        os.path.join(save_dir, save_name),
    )


class ADELoss(nn.Module):
    def __init__(self):
        super(ADELoss, self).__init__()

    def forward(self, trajs, gts):
        err = torch.sqrt(((trajs - gts) ** 2).sum(2))

        ade1 = err.mean()

        return ade1


if __name__ == "__main__":
    main()
