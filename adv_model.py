
# batch_size = 32, n_actor = 128, 32 actor_ctrs, actors = [n,128]

from distutils.util import change_root
import numpy as np
import os
import sys
from fractions import gcd
from numbers import Number

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from data_adv_new import ArgoDataset, collate_fn
from torch.nn.modules import loss
from utils import gpu, to_long,  Optimizer, StepLR

from layers import Conv1d, Res1d, Linear, LinearRes, Null
from numpy import float64, ndarray
from typing import Any, Callable, Dict, List, Optional, Tuple, Type, Union
from torch.autograd import Variable
from torch import sigmoid
import itertools
import copy
from core.model.vectornet import VectorNet, OriginalVectorNet
from core.model.TNT import TNT


torch.cuda.set_device(0)

file_path = os.path.abspath(__file__)
root_path = os.path.dirname(file_path)
model_name = os.path.basename(file_path).split(".")[0]

### config ###
config = dict()
"""Train"""
config["display_iters"] = 205942
config["val_iters"] = 205942 * 2
config["save_freq"] = 1.0
config["epoch"] = 0
config["horovod"] = True
config["opt"] = "adam"
config["num_epochs"] = 500
config["lr"] = [1e-3, 1e-4]
config["lr_epochs"] = [32]
config["lr_func"] = StepLR(config["lr"], config["lr_epochs"])


if "save_dir" not in config:
    config["save_dir"] = os.path.join(
        root_path, "results", model_name
    )

if not os.path.isabs(config["save_dir"]):
    config["save_dir"] = os.path.join(root_path, "results", config["save_dir"])

config["batch_size"] = 32
config["val_batch_size"] = 32
config["workers"] = 0
config["val_workers"] = config["workers"]


"""Dataset"""
# Raw Dataset

config["train_split"] = os.path.join(
    root_path, "dataset_test/interm_data/val_intermediate"
)

config["val_split"] = os.path.join(root_path, "dataset_test/interm_data/val_intermediate")
config["test_split"] = os.path.join(root_path, "dataset_test/interm_data/test_intermediate")

# Preprocessed Dataset
config["preprocess"] = True # whether use preprocess or not
config["preprocess_train"] = os.path.join(
    root_path, "dataset","preprocess", "train_crs_dist6_angle90.p"
)
config["preprocess_val"] = os.path.join(
    root_path,"dataset", "preprocess", "val_crs_dist6_angle90.p"
)
config['preprocess_test'] = os.path.join(root_path, "dataset",'preprocess', 'test_test.p')

"""Model"""
config["rot_aug"] = False
config["pred_range"] = [-100.0, 100.0, -100.0, 100.0]
config["num_scales"] = 6
config["n_actor"] = 128
config["n_map"] = 128
config["actor2map_dist"] = 7.0
config["map2actor_dist"] = 6.0
config["actor2actor_dist"] = 100.0
# config["pred_size"] = 30
config["pred_size"] = 20 # 修改为预测历史轨迹
config["pred_step"] = 1
config["num_preds"] = config["pred_size"] // config["pred_step"]
config["num_mods"] = 6
config["cls_coef"] = 1.0
config["reg_coef"] = 1.0
config["mgn"] = 0.2
config["cls_th"] = 2.0
config["cls_ignore"] = 0.2

config["tnt_num_features"] = 10
config["tnt_horizon"] = 30
config["tnt_num_graph_layer"] = 1
config["tnt_aux_loss"] = True
### end of config ###

class BaseModel(nn.Module):
    '''
    Base model defining loading and storing methods.
    '''
    def save(self, path):
        torch.save(self.state_dict(), path)

    @classmethod
    def load(cls, path, *args, **kwargs):
        model = cls(*args, **kwargs)
        model.load_state_dict(torch.load(path, map_location='cpu'))
        model.eval()
        return model



class feature_net(nn.Module):
    """
    Lane Graph Network contains following components:
        1. ActorNet: a 1D CNN to process the trajectory input
        2. MapNet: LaneGraphCNN to learn structured map representations 
           from vectorized map data
        3. Actor-Map Fusion Cycle: fuse the information between actor nodes 
           and lane nodes:
            a. A2M: introduces real-time traffic information to 
                lane nodes, such as blockage or usage of the lanes
            b. M2M:  updates lane node features by propagating the 
                traffic information over lane graphs
            c. M2A: fuses updated map features with real-time traffic 
                information back to actors
            d. A2A: handles the interaction between actors and produces
                the output actor features
        4. PredNet: prediction header for motion forecasting using 
           feature from A2A
    """
    def __init__(self, config):
        super(feature_net, self).__init__()
        self.config = config

        self.actor_net = ActorNet(config)
        self.map_net = MapNet(config)

        self.a2m = A2M(config)
        self.m2m = M2M(config)
        self.m2a = M2A(config)
        self.a2a = A2A(config)




    def forward(self, data: Dict) -> Dict[str, List[Tensor]]:
        # construct actor feature
        actors, actor_idcs = actor_gather(gpu(data["feats"]))
        actor_ctrs = gpu(data["ctrs"])
        actors = self.actor_net(actors)
        
        #print()
        # construct map features
        graph = graph_gather(to_long(gpu(data["graph"])))
        nodes, node_idcs, node_ctrs = self.map_net(graph)

       
        # actor-map fusion cycle 
        nodes = self.a2m(nodes, graph, actors, actor_idcs, actor_ctrs)
        nodes = self.m2m(nodes, graph)
        actors = self.m2a(actors, actor_idcs, actor_ctrs, nodes, node_idcs, node_ctrs)
        actors = self.a2a(actors, actor_idcs, actor_ctrs)

   
        return actors, actor_idcs, actor_ctrs





class base_encoder(BaseModel):
    '''
    Encoder network.
    '''
    def __init__(self, z_size=6, n_classes=3):
        super(base_encoder, self).__init__()
        self.config = config
        norm = "GN"
        ng = 1

        n_actor = config["n_actor"]
        self.feature = LinearRes(n_actor, n_actor, norm=norm, ng=ng)
        self.gauss = nn.Linear(n_actor, z_size)
        self.lin_cat = nn.Linear(n_actor,n_classes)
        self.agg = nn.Linear(n_actor,1)
        self.linagg = nn.Linear(1,1)


    def forward(self, actors):
        x = self.feature(actors)    
        z_gauss = self.gauss(x)
        z_cat = F.softmax(self.lin_cat(x),dim=1)
        z_agg = self.agg(x)
        z_agg = F.relu(z_agg)
        z_agg = self.linagg(z_agg)
        latent = torch.cat([z_cat,z_gauss,z_agg],1)
        return latent #latent[:,:,:3], latent[:,:,3:13], latent[:,:,-1:]






class Aae_encoder(BaseModel):
    '''
    Encoder network. encode features into the latent space. There are 6 branches; 10 d latent vector, 4 of which are semantic ones. 
    '''
    def __init__(self, hidden_size=512, z_size=4, n_classes=3, dropout=0):
        super(Aae_encoder, self).__init__()
    
        self.config = config
        norm = "GN"
        ng = 1

        n_actor = config["n_actor"]

        pred = []
        for i in range(config["num_mods"]):
            pred.append(
                base_encoder(z_size=6, n_classes=3)
            )
        self.pred = nn.ModuleList(pred)
    


    def forward(self, actors):
        preds = []
        for i in range(len(self.pred)):
            preds.append(self.pred[i](actors))
        latent = torch.cat([x.unsqueeze(1) for x in preds], 1)
        #print(latent.size(),'latent_size')
        return latent 




class Aae_decoder(BaseModel):
    '''
    Decoder network. Decode the latent vectors into trajectory waypoints
    '''
    def __init__(self, config = config, input_size=2 * config["num_preds"], hidden_size=1000, z_size=6, n_classes=3):
        super(Aae_decoder, self).__init__()
        self.lin1 = nn.Linear(z_size + n_classes + 1, hidden_size)
        self.lin2 = nn.Linear(hidden_size, hidden_size)
        self.lin3 = nn.Linear(hidden_size, input_size)

        norm = "GN"
        ng = 1
        self.config = config
        n_actor = config["n_actor"]
        self.att_dest = AttDest(n_actor)
        self.cls = nn.Sequential(
            LinearRes(n_actor, n_actor, norm=norm, ng=ng), nn.Linear(n_actor, 1)
        )

    def forward(self, latent, actor_idcs,actor_ctrs, actors):

        x = latent
        x = self.lin1(x)

        x = F.relu(x)
        x = self.lin2(x)
        x = F.relu(x)
        x = self.lin3(x)
        # reg = x.view(x.size(0),-1, 30, 2)
        reg = x.view(x.size(0), -1, 20, 2)
        out = dict()
        out["cls"], out["reg"],out["latent1"]= [], [], []
        out["ori"] = []
        for i in range(len(actor_idcs)):
            idcs = actor_idcs[i]
            out["ori"].append(reg[idcs])
            ctrs = actor_ctrs[i].view(-1, 1, 1, 2)
            reg[idcs] = reg[idcs] + ctrs

            
        dest_ctrs = reg[:, :, -1].detach()
        feats = self.att_dest(actors, torch.cat(actor_ctrs, 0), dest_ctrs)
        cls = self.cls(feats).view(-1, self.config["num_mods"])

        cls, sort_idcs = cls.sort(1, descending=True)
        row_idcs = torch.arange(len(sort_idcs)).long().to(sort_idcs.device)
        row_idcs = row_idcs.view(-1, 1).repeat(1, sort_idcs.size(1)).view(-1)
        sort_idcs = sort_idcs.view(-1)
        reg = reg[row_idcs, sort_idcs].view(cls.size(0), cls.size(1), -1, 2)
        latent = latent[row_idcs,sort_idcs].view(cls.size(0),cls.size(1),-1)

        out['actor'] = actors
        out['latent'] = latent


        for i in range(len(actor_idcs)):
            idcs = actor_idcs[i]
            ctrs = actor_ctrs[i].view(-1, 1, 1, 2)
            out["cls"].append(cls[idcs])
            out["reg"].append(reg[idcs])
            
            out["latent1"].append(latent[idcs])
            
        return out



class D_net_cat(BaseModel):
    '''
    Categorical descriminator network for lateral dir.
    '''
    def __init__(self, n_classes=3, hidden_size=1000):
        super(D_net_cat, self).__init__()
        self.lin1 = nn.Linear(n_classes, hidden_size)
        self.lin2 = nn.Linear(hidden_size, hidden_size)
        self.lin3 = nn.Linear(hidden_size, 1)

    def forward(self, x):
        x = self.lin1(x)
        x = F.relu(x)
        #x = F.dropout(x, p=0, training=self.training)
        x = self.lin2(x)
        x = F.relu(x)
        x = self.lin3(x)
        return sigmoid(x)
    
class D_net_gauss(BaseModel):
    '''
    Gaussian descriminator network for gaussian dist.
    '''
    def __init__(self, z_size=6, hidden_size=1000):
        super(D_net_gauss, self).__init__()
        self.lin1 = nn.Linear(z_size, hidden_size)
        self.lin2 = nn.Linear(hidden_size, hidden_size)
        self.lin3 = nn.Linear(hidden_size, 1)

    def forward(self, x):
        #x = F.dropout(self.lin1(x), p=0, training=self.training)
        x = self.lin1(x)
        x = F.relu(x)
        x = self.lin2(x)
        #x = F.dropout(self.lin2(x), p=0, training=self.training)
        x = F.relu(x)
        return sigmoid(self.lin3(x))

class D_net_agg(BaseModel):
    '''
    Gaussian descriminator network for longitudinal dir (aggressiveness).
    '''
    def __init__(self, z_size=1, hidden_size=1000):
        super(D_net_agg, self).__init__()
        self.lin1 = nn.Linear(z_size, hidden_size)
        self.lin2 = nn.Linear(hidden_size, hidden_size)
        self.lin3 = nn.Linear(hidden_size, 1)

    def forward(self, x):

        x = self.lin1(x)
        x = F.relu(x)
        x = self.lin2(x)
        x = F.relu(x)
        return sigmoid(self.lin3(x))





def actor_gather(actors: List[Tensor]) -> Tuple[Tensor, List[Tensor]]:
    batch_size = len(actors)
    num_actors = [len(x) for x in actors]
    #print(actors[0],'actors0')
    actors = [x.transpose(1, 2) for x in actors]
    
    actors = torch.cat(actors, 0)
    

    actor_idcs = []
    count = 0
    for i in range(batch_size):
        idcs = torch.arange(count, count + num_actors[i]).to(actors.device)
        actor_idcs.append(idcs)
        count += num_actors[i]
    return actors, actor_idcs


def graph_gather(graphs):
    batch_size = len(graphs)
    node_idcs = []
    count = 0
    counts = []
    for i in range(batch_size):
        counts.append(count)
        idcs = torch.arange(count, count + graphs[i]["num_nodes"]).to(
            graphs[i]["feats"].device
        )
        node_idcs.append(idcs)
        count = count + graphs[i]["num_nodes"]

    graph = dict()
    graph["idcs"] = node_idcs
    graph["ctrs"] = [x["ctrs"] for x in graphs]

    for key in ["feats", "turn", "control", "intersect"]:
        graph[key] = torch.cat([x[key] for x in graphs], 0)

    for k1 in ["pre", "suc"]:
        graph[k1] = []
        for i in range(len(graphs[0]["pre"])):
            graph[k1].append(dict())
            for k2 in ["u", "v"]:
                graph[k1][i][k2] = torch.cat(
                    [graphs[j][k1][i][k2] + counts[j] for j in range(batch_size)], 0
                )

    for k1 in ["left", "right"]:
        graph[k1] = dict()
        for k2 in ["u", "v"]:
            temp = [graphs[i][k1][k2] + counts[i] for i in range(batch_size)]
            temp = [
                x if x.dim() > 0 else graph["pre"][0]["u"].new().resize_(0)
                for x in temp
            ]
            graph[k1][k2] = torch.cat(temp)
    return graph


class ActorNet(nn.Module):
    """
    Actor feature extractor with Conv1D
    """
    def __init__(self, config):
        super(ActorNet, self).__init__()
        self.config = config
        norm = "GN"
        ng = 1

        n_in = 3
        n_out = [32, 64, 128]
        blocks = [Res1d, Res1d, Res1d]
        num_blocks = [2, 2, 2]

        groups = []
        for i in range(len(num_blocks)):
            group = []
            if i == 0:
                group.append(blocks[i](n_in, n_out[i], norm=norm, ng=ng))
            else:
                group.append(blocks[i](n_in, n_out[i], stride=2, norm=norm, ng=ng))

            for j in range(1, num_blocks[i]):
                group.append(blocks[i](n_out[i], n_out[i], norm=norm, ng=ng))
            groups.append(nn.Sequential(*group))
            n_in = n_out[i]
        self.groups = nn.ModuleList(groups)

        n = config["n_actor"]
        lateral = []
        for i in range(len(n_out)):
            lateral.append(Conv1d(n_out[i], n, norm=norm, ng=ng, act=False))
        self.lateral = nn.ModuleList(lateral)

        self.output = Res1d(n, n, norm=norm, ng=ng)

    def forward(self, actors: Tensor) -> Tensor:
        out = actors

        outputs = []
        for i in range(len(self.groups)):
            out = self.groups[i](out)
            outputs.append(out)

        out = self.lateral[-1](outputs[-1])
        for i in range(len(outputs) - 2, -1, -1):
            out = F.interpolate(out, scale_factor=2, mode="linear", align_corners=False)
            out += self.lateral[i](outputs[i])

        out = self.output(out)[:, :, -1]
        return out


class MapNet(nn.Module):
    """
    Map Graph feature extractor with LaneGraphCNN
    """
    def __init__(self, config):
        super(MapNet, self).__init__()
        self.config = config
        n_map = config["n_map"]
        norm = "GN"
        ng = 1

        self.input = nn.Sequential(
            nn.Linear(2, n_map),
            nn.ReLU(inplace=True),
            Linear(n_map, n_map, norm=norm, ng=ng, act=False),
        )
        self.seg = nn.Sequential(
            nn.Linear(2, n_map),
            nn.ReLU(inplace=True),
            Linear(n_map, n_map, norm=norm, ng=ng, act=False),
        )

        keys = ["ctr", "norm", "ctr2", "left", "right"]
        for i in range(config["num_scales"]):
            keys.append("pre" + str(i))
            keys.append("suc" + str(i))

        fuse = dict()
        for key in keys:
            fuse[key] = []

        for i in range(4):
            for key in fuse:
                if key in ["norm"]:
                    fuse[key].append(nn.GroupNorm(gcd(ng, n_map), n_map))
                elif key in ["ctr2"]:
                    fuse[key].append(Linear(n_map, n_map, norm=norm, ng=ng, act=False))
                else:
                    fuse[key].append(nn.Linear(n_map, n_map, bias=False))

        for key in fuse:
            fuse[key] = nn.ModuleList(fuse[key])
        self.fuse = nn.ModuleDict(fuse)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, graph):
        if (
            len(graph["feats"]) == 0
            or len(graph["pre"][-1]["u"]) == 0
            or len(graph["suc"][-1]["u"]) == 0
        ):
            temp = graph["feats"]
            #if "node_idcs" in graph.keys():
            return (
                temp.new().resize_(0),
                [temp.new().long().resize_(0) for x in graph["idcs"]],
                temp.new().resize_(0),
            )
            


        ctrs = torch.cat(graph["ctrs"], 0)
        feat = self.input(ctrs)
        feat += self.seg(graph["feats"])
        feat = self.relu(feat)

        """fuse map"""
        res = feat
        for i in range(len(self.fuse["ctr"])):
            temp = self.fuse["ctr"][i](feat)
            for key in self.fuse:
                if key.startswith("pre") or key.startswith("suc"):
                    k1 = key[:3]
                    k2 = int(key[3:])
                    temp.index_add_(
                        0,
                        graph[k1][k2]["u"],
                        self.fuse[key][i](feat[graph[k1][k2]["v"]]),
                    )

            if len(graph["left"]["u"] > 0):
                temp.index_add_(
                    0,
                    graph["left"]["u"],
                    self.fuse["left"][i](feat[graph["left"]["v"]]),
                )
            if len(graph["right"]["u"] > 0):
                temp.index_add_(
                    0,
                    graph["right"]["u"],
                    self.fuse["right"][i](feat[graph["right"]["v"]]),
                )

            feat = self.fuse["norm"][i](temp)
            feat = self.relu(feat)

            feat = self.fuse["ctr2"][i](feat)
            feat += res
            feat = self.relu(feat)
            res = feat
        return feat, graph["idcs"], graph["ctrs"]


class A2M(nn.Module):
    """
    Actor to Map Fusion:  fuses real-time traffic information from
    actor nodes to lane nodes
    """
    def __init__(self, config):
        super(A2M, self).__init__()
        self.config = config
        n_map = config["n_map"]
        norm = "GN"
        ng = 1

        """fuse meta, static, dyn"""
        self.meta = Linear(n_map + 4, n_map, norm=norm, ng=ng)
        att = []
        for i in range(2):
            att.append(Att(n_map, config["n_actor"]))
        self.att = nn.ModuleList(att)

    def forward(self, feat: Tensor, graph: Dict[str, Union[List[Tensor], Tensor, List[Dict[str, Tensor]], Dict[str, Tensor]]], actors: Tensor, actor_idcs: List[Tensor], actor_ctrs: List[Tensor]) -> Tensor:
        """meta, static and dyn fuse using attention"""
        meta = torch.cat(
            (
                graph["turn"],
                graph["control"].unsqueeze(1),
                graph["intersect"].unsqueeze(1),
            ),
            1,
        )
        feat = self.meta(torch.cat((feat, meta), 1))

        for i in range(len(self.att)):
            feat = self.att[i](
                feat,
                graph["idcs"],
                graph["ctrs"],
                actors,
                actor_idcs,
                actor_ctrs,
                self.config["actor2map_dist"],
            )
        return feat


class M2M(nn.Module):
    """
    The lane to lane block: propagates information over lane
            graphs and updates the features of lane nodes
    """
    def __init__(self, config):
        super(M2M, self).__init__()
        self.config = config
        n_map = config["n_map"]
        norm = "GN"
        ng = 1

        keys = ["ctr", "norm", "ctr2", "left", "right"]
        for i in range(config["num_scales"]):
            keys.append("pre" + str(i))
            keys.append("suc" + str(i))

        fuse = dict()
        for key in keys:
            fuse[key] = []

        for i in range(4):
            for key in fuse:
                if key in ["norm"]:
                    fuse[key].append(nn.GroupNorm(gcd(ng, n_map), n_map))
                elif key in ["ctr2"]:
                    fuse[key].append(Linear(n_map, n_map, norm=norm, ng=ng, act=False))
                else:
                    fuse[key].append(nn.Linear(n_map, n_map, bias=False))

        for key in fuse:
            fuse[key] = nn.ModuleList(fuse[key])
        self.fuse = nn.ModuleDict(fuse)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, feat: Tensor, graph: Dict) -> Tensor:
        """fuse map"""
        res = feat
        for i in range(len(self.fuse["ctr"])):
            temp = self.fuse["ctr"][i](feat)
            for key in self.fuse:
                if key.startswith("pre") or key.startswith("suc"):
                    k1 = key[:3]
                    k2 = int(key[3:])
                    temp.index_add_(
                        0,
                        graph[k1][k2]["u"],
                        self.fuse[key][i](feat[graph[k1][k2]["v"]]),
                    )

            if len(graph["left"]["u"] > 0):
                temp.index_add_(
                    0,
                    graph["left"]["u"],
                    self.fuse["left"][i](feat[graph["left"]["v"]]),
                )
            if len(graph["right"]["u"] > 0):
                temp.index_add_(
                    0,
                    graph["right"]["u"],
                    self.fuse["right"][i](feat[graph["right"]["v"]]),
                )

            feat = self.fuse["norm"][i](temp)
            feat = self.relu(feat)

            feat = self.fuse["ctr2"][i](feat)
            feat += res
            feat = self.relu(feat)
            res = feat
        return feat


class M2A(nn.Module):
    """
    The lane to actor block fuses updated
        map information from lane nodes to actor nodes
    """
    def __init__(self, config):
        super(M2A, self).__init__()
        self.config = config
        norm = "GN"
        ng = 1

        n_actor = config["n_actor"]
        n_map = config["n_map"]

        att = []
        for i in range(2):
            att.append(Att(n_actor, n_map))
        self.att = nn.ModuleList(att)

    def forward(self, actors: Tensor, actor_idcs: List[Tensor], actor_ctrs: List[Tensor], nodes: Tensor, node_idcs: List[Tensor], node_ctrs: List[Tensor]) -> Tensor:
        for i in range(len(self.att)):
            actors = self.att[i](
                actors,
                actor_idcs,
                actor_ctrs,
                nodes,
                node_idcs,
                node_ctrs,
                self.config["map2actor_dist"],
            )
        return actors


class A2A(nn.Module):
    """
    The actor to actor block performs interactions among actors.
    """
    def __init__(self, config):
        super(A2A, self).__init__()
        self.config = config
        norm = "GN"
        ng = 1

        n_actor = config["n_actor"]
        n_map = config["n_map"]

        att = []
        for i in range(2):
            att.append(Att(n_actor, n_actor))
        self.att = nn.ModuleList(att)

    def forward(self, actors: Tensor, actor_idcs: List[Tensor], actor_ctrs: List[Tensor]) -> Tensor:
        for i in range(len(self.att)):
            actors = self.att[i](
                actors,
                actor_idcs,
                actor_ctrs,
                actors,
                actor_idcs,
                actor_ctrs,
                self.config["actor2actor_dist"],
            )
        return actors


class EncodeDist(nn.Module):
    def __init__(self, n, linear=True):
        super(EncodeDist, self).__init__()
        norm = "GN"
        ng = 1

        block = [nn.Linear(2, n), nn.ReLU(inplace=True)]

        if linear:
            block.append(nn.Linear(n, n))

        self.block = nn.Sequential(*block)

    def forward(self, dist):
        x, y = dist[:, :1], dist[:, 1:]
        dist = torch.cat(
            (
                torch.sign(x) * torch.log(torch.abs(x) + 1.0),
                torch.sign(y) * torch.log(torch.abs(y) + 1.0),
            ),
            1,
        )

        dist = self.block(dist)
        return dist


class PredNet(nn.Module):
    """
    Final motion forecasting with Linear Residual block
    """
    def __init__(self, config):
        super(PredNet, self).__init__()
        self.config = config
        norm = "GN"
        ng = 1

        n_actor = config["n_actor"]

        pred = []
        for i in range(config["num_mods"]):
            pred.append(
                nn.Sequential(
                    LinearRes(n_actor, n_actor, norm=norm, ng=ng),
                    nn.Linear(n_actor, 2 * config["num_preds"]),
                )
            )
        self.pred = nn.ModuleList(pred)

        self.att_dest = AttDest(n_actor)
        self.cls = nn.Sequential(
            LinearRes(n_actor, n_actor, norm=norm, ng=ng), nn.Linear(n_actor, 1)
        )

    def forward(self, actors: Tensor, actor_idcs: List[Tensor], actor_ctrs: List[Tensor]) -> Dict[str, List[Tensor]]:
        preds = []
        for i in range(len(self.pred)):
            preds.append(self.pred[i](actors))
        reg = torch.cat([x.unsqueeze(1) for x in preds], 1)
        
        reg = reg.view(reg.size(0), reg.size(1), -1, 2)

        for i in range(len(actor_idcs)):
            idcs = actor_idcs[i]
            ctrs = actor_ctrs[i].view(-1, 1, 1, 2)
            reg[idcs] = reg[idcs] + ctrs

        dest_ctrs = reg[:, :, -1].detach()
        feats = self.att_dest(actors, torch.cat(actor_ctrs, 0), dest_ctrs)
        cls = self.cls(feats).view(-1, self.config["num_mods"])

        cls, sort_idcs = cls.sort(1, descending=True)
        row_idcs = torch.arange(len(sort_idcs)).long().to(sort_idcs.device)
        row_idcs = row_idcs.view(-1, 1).repeat(1, sort_idcs.size(1)).view(-1)
        sort_idcs = sort_idcs.view(-1)
        reg = reg[row_idcs, sort_idcs].view(cls.size(0), cls.size(1), -1, 2)

        out = dict()
        out["cls"], out["reg"] = [], []
        for i in range(len(actor_idcs)):
            idcs = actor_idcs[i]
            ctrs = actor_ctrs[i].view(-1, 1, 1, 2)
            out["cls"].append(cls[idcs])
            out["reg"].append(reg[idcs])
        return out


class Att(nn.Module):
    """
    Attention block to pass context nodes information to target nodes
    This is used in Actor2Map, Actor2Actor, Map2Actor and Map2Map
    """
    def __init__(self, n_agt: int, n_ctx: int) -> None:
        super(Att, self).__init__()
        norm = "GN"
        ng = 1

        self.dist = nn.Sequential(
            nn.Linear(2, n_ctx),
            nn.ReLU(inplace=True),
            Linear(n_ctx, n_ctx, norm=norm, ng=ng),
        )

        self.query = Linear(n_agt, n_ctx, norm=norm, ng=ng)

        self.ctx = nn.Sequential(
            Linear(3 * n_ctx, n_agt, norm=norm, ng=ng),
            nn.Linear(n_agt, n_agt, bias=False),
        )

        self.agt = nn.Linear(n_agt, n_agt, bias=False)
        self.norm = nn.GroupNorm(gcd(ng, n_agt), n_agt)
        self.linear = Linear(n_agt, n_agt, norm=norm, ng=ng, act=False)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, agts: Tensor, agt_idcs: List[Tensor], agt_ctrs: List[Tensor], ctx: Tensor, ctx_idcs: List[Tensor], ctx_ctrs: List[Tensor], dist_th: float) -> Tensor:
        res = agts
        if len(ctx) == 0:
            agts = self.agt(agts)
            agts = self.relu(agts)
            agts = self.linear(agts)
            agts += res
            agts = self.relu(agts)
            return agts

        batch_size = len(agt_idcs)
        hi, wi = [], []
        hi_count, wi_count = 0, 0
        for i in range(batch_size):
        
            dist = agt_ctrs[i].view(-1, 1, 2) - ctx_ctrs[i].view(1, -1, 2)
            dist = torch.sqrt((dist ** 2).sum(2))
            mask = dist <= dist_th

            idcs = torch.nonzero(mask, as_tuple=False)
            if len(idcs) == 0:
                continue

            hi.append(idcs[:, 0] + hi_count)
            wi.append(idcs[:, 1] + wi_count)
            hi_count += len(agt_idcs[i])
            wi_count += len(ctx_idcs[i])
        hi = torch.cat(hi, 0)
        wi = torch.cat(wi, 0)

        agt_ctrs = torch.cat(agt_ctrs, 0)
        ctx_ctrs = torch.cat(ctx_ctrs, 0)
        dist = agt_ctrs[hi] - ctx_ctrs[wi]
        dist = self.dist(dist)

        query = self.query(agts[hi])

        ctx = ctx[wi]
        ctx = torch.cat((dist, query, ctx), 1)
        ctx = self.ctx(ctx)

        agts = self.agt(agts)
        agts.index_add_(0, hi, ctx)
        agts = self.norm(agts)
        agts = self.relu(agts)

        agts = self.linear(agts)
        agts += res
        agts = self.relu(agts)
        return agts


class AttDest(nn.Module):
    def __init__(self, n_agt: int):
        super(AttDest, self).__init__()
        norm = "GN"
        ng = 1

        self.dist = nn.Sequential(
            nn.Linear(2, n_agt),
            nn.ReLU(inplace=True),
            Linear(n_agt, n_agt, norm=norm, ng=ng),
        )

        self.agt = Linear(2 * n_agt, n_agt, norm=norm, ng=ng)

    def forward(self, agts: Tensor, agt_ctrs: Tensor, dest_ctrs: Tensor) -> Tensor:
        n_agt = agts.size(1)
        num_mods = dest_ctrs.size(1)

        dist = (agt_ctrs.unsqueeze(1) - dest_ctrs).view(-1, 2)
        dist = self.dist(dist)
        agts = agts.unsqueeze(1).repeat(1, num_mods, 1).view(-1, n_agt)

        agts = torch.cat((dist, agts), 1)
        agts = self.agt(agts)
        return agts
    



class PredLoss(nn.Module):
    def __init__(self, config):
        super(PredLoss, self).__init__()
        self.config = config
        self.reg_loss = nn.SmoothL1Loss(reduction="sum")
        # self.victm_model = tnt_model = TNT(config["tnt_num_features"],
        #                 config["tnt_horizon"],
        #                 num_global_graph_layer=config["tnt_num_graph_layer"],
        #                 with_aux=config["tnt_aux_loss"],
        #                 device='cuda:0'
        #                 )
        # self.victm_model = self.victm_model.to('cuda:0')
        # self.victm_model.load_state_dict(torch.load('best_TNT.pth'))

    def forward(self, out: Dict[str, List[Tensor]], gt_preds: List[Tensor], has_preds: List[Tensor]) -> Dict[str, Union[Tensor, int]]:

        cls, reg = out["cls"], out["reg"]
        cls = torch.cat([x for x in cls], 0)
        reg = torch.cat([x for x in reg], 0)
        gt_preds = torch.cat([x for x in gt_preds], 0)
        has_preds = torch.cat([x for x in has_preds], 0)
        
        #print(reg[:,0,:,:],'reg_origin')
        #print(gt_preds.size(),'gt_size')
        loss_out = dict()
        zero = 0.0 * (cls.sum() + reg.sum())
        loss_out["cls_loss"] = zero.clone()
        loss_out["num_cls"] = 0
        loss_out["reg_loss"] = zero.clone()
        loss_out["num_reg"] = 0

        num_mods, num_preds = self.config["num_mods"], self.config["num_preds"]
        # assert(has_preds.all())

        last = has_preds.float() + 0.1 * torch.arange(num_preds).float().to(
            has_preds.device
        ) / float(num_preds)
        max_last, last_idcs = last.max(1)
        mask = max_last > 1.0

        cls = cls[mask]
        reg = reg[mask]
        # gt_preds = gt_preds[mask]
        has_preds = has_preds[mask][0:1]
        last_idcs = last_idcs[mask]

        # row_idcs = torch.arange(len(last_idcs)).long().to(last_idcs.device)
        row_idcs = torch.zeros((1,), dtype=torch.int64)
        gt_preds = gt_preds.unsqueeze(0)
        dist = []
        for j in range(num_mods):
            dist.append(
                torch.sqrt(
                    (
                        (reg[row_idcs, j, last_idcs[0:1]] - gt_preds[row_idcs, last_idcs[0:1]])
                        ** 2
                    ).sum(1)
                )
            )
        dist = torch.cat([x.unsqueeze(1) for x in dist], 1)
        min_dist, min_idcs = dist.min(1)
        row_idcs = torch.arange(len(min_idcs)).long().to(min_idcs.device)

        mgn = cls[row_idcs, min_idcs].unsqueeze(1) - cls
        mask0 = (min_dist < self.config["cls_th"]).view(-1, 1)
        mask1 = dist - min_dist.view(-1, 1) > self.config["cls_ignore"]
        mgn = mgn[0:1][mask0 * mask1]
        mask = mgn < self.config["mgn"]
        coef = self.config["cls_coef"]
        loss_out["cls_loss"] += coef * (
            self.config["mgn"] * mask.sum() - mgn[mask].sum()
        )
        loss_out["num_cls"] += mask.sum().item()

        reg = reg[row_idcs, min_idcs]
        coef = self.config["reg_coef"]
        # loss_out["reg_loss"] += coef * self.reg_loss(
        #     reg[has_preds], gt_preds[has_preds]
        # )
        # self.victm_model

        loss_out["num_reg"] += has_preds.sum().item()


        return loss_out




class Loss(nn.Module):
    def __init__(self, config):
        super(Loss, self).__init__()
        self.config = config
        self.pred_loss = PredLoss(config)

    def forward(self, out: Dict, data: Dict) -> Dict:
        # loss_out = self.pred_loss(out, gpu(data["gt_preds"]), gpu(data["has_preds"]))
        # 本处理数据中缺少关键的has_obss，因此考虑将data['has_preds']替换为全True的矩阵，毕竟我只需要关注AV和OTHERS
        his_obs = []
        his_obs.append(torch.ones((data['has_preds'][0].shape[0], 20), dtype=torch.bool))
        copy_data = copy.deepcopy(data)
        copy_data["feats"] = gpu(copy_data["feats"])
        # print(trajs[0],"orin_trahs")
        rot, orig = gpu(copy_data["rot"]), gpu(copy_data["orig"])
        trajs = [x[0:1] for x in copy_data["feats"]]
        trajs = torch.cat(trajs)  # [:,:,:-1]
        trajs = trajs.clone().detach().to(rot[0].device)
        trajs0 = trajs[:, :, :-1]

        pos = torch.zeros(trajs0.size()).to(rot[0].device)
        input_gt = torch.zeros(trajs0.size()).to(rot[0].device)

        for i in range(trajs0.size()[1]):
            pos[:, i] = torch.sum(trajs0[:, :i + 1, :], dim=1)

        pos = torch.flip(pos, dims=[1])
        for i in range(trajs0.size()[0]):
            input_gt[i] = torch.matmul(-pos[i], rot[i]) + orig[i].view(1, 2)
        loss_out = self.pred_loss(out, gpu(input_gt), his_obs)
        loss_out["loss"] = loss_out["cls_loss"] / (
            loss_out["num_cls"] + 1e-10
        ) + loss_out["reg_loss"] / (loss_out["num_reg"] + 1e-10) 
        return loss_out





class ClassLoss(nn.Module):
    '''
    Calculate the cross-entropy loss for lateral intention in the latent space
    '''
    def __init__(self, config):
        super(ClassLoss, self).__init__()
        self.config = config
        self.class_loss= nn.CrossEntropyLoss()
    def forward(self, z_fake, data):
        
        true = torch.tensor(True).to(z_fake.device)
        false = torch.tensor(False).to(z_fake.device)

        intention = torch.cat([x for x in gpu(data["intentions"])],0)
        # has_preds= torch.cat([x for x in gpu(data["has_preds"])],0)
        has_preds = torch.ones((gpu(data['has_preds'])[0].shape[0], 20), dtype=torch.bool)
        last_preds= torch.cat([x for x in gpu(data["last_preds"])],0) 


        num_mods, num_preds = self.config["num_mods"], self.config["num_preds"]               
        last = has_preds.float() + 0.1 * torch.arange(num_preds).float().to(
            has_preds.device
        ) / float(num_preds)

        max_last, last_idcs = last.max(1)
        mask = max_last > 1.0

        z_fake = z_fake[mask]
        last_preds = last_preds[mask]
        z_fake = z_fake[last_preds]
        index = torch.where(intention==0,false, true)
        class_loss = self.class_loss(z_fake,intention)
        class_loss = class_loss#+loss_bias
        return class_loss

class AggLoss(nn.Module):
    '''
    Calculate the MSE for longitudinal vector in the latent space
    '''
    def __init__(self, config):
        super(AggLoss, self).__init__()
        self.config = config
        self.agg_loss = nn.MSELoss()
        
        self.std = 4
    def forward(self, z_agg, agt_ctrs, data, mean, std):

        graphs = gpu(data["graph"])
        agt_feats = gpu(data["feats"])
        ctx_ctrs = [x["ctrs"] for x in graphs]
        node_idcs =  [x["lane_idcs"] for x in graphs]
        positive = torch.tensor(1.0).to(node_idcs[0].device)
        negative = torch.tensor(-1.0).to(node_idcs[0].device)
        true = torch.tensor(True).to(node_idcs[0].device)
        false = torch.tensor(False).to(node_idcs[0].device)
        inf = torch.tensor(1000.0).to(node_idcs[0].device)

        agt_ctrs = gpu(data['gt_ctrs'])
        is_aggs = []
        agg = []
        for i in range(len(agt_ctrs)):
            
            agent_dist = agt_ctrs[i].view(-1,1,2) - agt_ctrs[i].view(1, -1, 2)
            agent_dist = torch.sqrt((agent_dist ** 2).sum(2))

            dist = agt_ctrs[i].view(-1, 1, 2) - ctx_ctrs[i].view(1, -1, 2)

            dist = torch.sqrt((dist ** 2).sum(2))
            min_dist_index = torch.argmin(dist, dim = 1)
            veh_lane = node_idcs[i][min_dist_index]

            speed = torch.sqrt(((agt_feats[i][:,1]-agt_feats[i][:,0])** 2).sum(1))/0.1 + 0.001

            direction = agt_feats[i][:,-1,1] - agt_feats[i][:,-2,1]
           
            position = agt_feats[i][:,-1,1].view(-1, 1) - agt_feats[i][:,-1,1].view(1, -1)
            posd = torch.where(direction>0, positive, negative)
            front = position*posd.t()

            direction_matrix = posd.view(-1,1) - posd.view(1,-1)
            direction_matrix = torch.where(direction_matrix==0,true, false)
            agent_time = agent_dist/speed
            lane_diff = veh_lane.view(-1,1) - veh_lane.view(1,-1)
            index = torch.where((lane_diff == 0)  & (front<0),true, false)
            agent_time = torch.where(agent_time == 0, inf, agent_time)
            for agent in range(index.size()[0]):
                if true in index[agent]:
                    agg_proposal = torch.min(agent_time[index[agent]])
                    if agg_proposal < mean+3*std:

                        agg.append(agg_proposal)

                        is_aggs.append(True)
                    else:
                        is_aggs.append(False)
                else:
                    is_aggs.append(False)
           
            #print(agg,'agg')

        aggs = torch.tensor(agg).to(node_idcs[0].device)
        is_aggs = torch.tensor(is_aggs).to(node_idcs[0].device)
        agg_list = aggs
        aggs = aggs - mean

        if is_aggs.size()[0]>1:
            z_agg = z_agg.squeeze()

        z_agg_valid = z_agg[is_aggs]
        agg_loss = self.agg_loss(z_agg_valid,aggs)
        
        return agg_loss,  agg_list




def get_model():
    seed = 6
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    aae_encoder = Aae_encoder()
    aae_decoder = Aae_decoder()
    D_cat = D_net_cat()
    D_gauss = D_net_gauss()
    D_agg = D_net_agg()
    net = feature_net(config)
    D_cat = D_cat.cuda()
    D_gauss = D_gauss.cuda()
    D_agg = D_agg.cuda()
    net = net.cuda()
    loss = Loss(config).cuda()
    class_loss = ClassLoss(config)
    agg_loss = AggLoss(config)
    enc_attack = Aae_encoder().cuda()
    dec_attack = Aae_decoder().cuda()
    net_attack = feature_net(config).cuda()
    tnt_model = TNT(config["tnt_num_features"],
                    config["tnt_horizon"],
                    num_global_graph_layer=config["tnt_num_graph_layer"],
                    with_aux=config["tnt_aux_loss"],
                    device='cuda:0'
                    )
    tnt_model = tnt_model.to('cuda:0')
    tnt_model.load_state_dict(torch.load('best_TNT.pth'))
    return config, ArgoDataset, collate_fn, net, loss, class_loss,agg_loss, aae_encoder, aae_decoder, D_cat, D_gauss, D_agg, net_attack, enc_attack, dec_attack, tnt_model

