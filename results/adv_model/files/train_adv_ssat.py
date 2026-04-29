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

from tqdm import trange
import torch
from torch.utils.data import Sampler, DataLoader
from utils import gpu, to_long,  Optimizer, StepLR
from torch import Tensor, nn

from utils import Logger, load_pretrain
from torch.autograd import Variable

import torch.optim as optim
import itertools

import math

from attack_traj import PGD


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

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') # the original is cuda:0

def _get_optimizers(Q, P, D_cat, D_gauss, D_agg,net,lr):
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
    auto_encoder_optim = optim.Adam(itertools.chain(net.parameters(), Q.parameters(), P.parameters()), lr=auto_encoder_lr)
    #auto_encoder_optim = optim.Adam(itertools.chain(Q.parameters(), P.parameters()), lr=auto_encoder_lr)
    P_optim = optim.Adam(P.parameters(),lr=auto_encoder_lr)
    Q_optim = optim.Adam(Q.parameters(),lr=auto_encoder_lr)
    G_optim = optim.Adam(Q.parameters(), lr=generator_lr)
    D_optim = optim.Adam(itertools.chain(D_gauss.parameters(), D_cat.parameters(),D_agg.parameters()), lr=discriminator_lr)


    classifier_optim = optim.Adam(Q.parameters(), lr=classifier_lr)

    agg_optim = optim.Adam(Q.parameters(), lr=agg_lr)
    optimizers = auto_encoder_optim, G_optim, D_optim, classifier_optim, P_optim,Q_optim,agg_optim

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
    config, Dataset, collate_fn, net, loss,class_loss, agg_loss,  aae_encoder, aae_decoder, D_cat, D_gauss,D_agg,  net_attack, enc_attack, dec_attack = model.get_model()
    #mode = args.modes
    att_pattern = args.att_pattern

    encoder_model = 'encoder'
    decoder_model = 'decoder'
    
    if args.resume or args.weight:
        ckpt_path = args.resume or args.weight
        if not os.path.isabs(ckpt_path):
            ckpt_path = os.path.join(config["save_dir"], ckpt_path)
        ckpt = torch.load(ckpt_path, map_location=lambda storage, loc: storage)
        load_pretrain(net, ckpt["state_dict"])
        
        aae_encoder.load_state_dict(torch.load(os.path.join(config["save_dir"], encoder_model))) #10.0 #encoder_mix127.00000000072525
        aae_decoder.load_state_dict(torch.load(os.path.join(config["save_dir"], decoder_model)))
        
        D_cat.load_state_dict(torch.load(os.path.join(config["save_dir"], 'D_cat_mix')))
        D_gauss.load_state_dict(torch.load(os.path.join(config["save_dir"], 'D_gauss_mix')))
        D_agg.load_state_dict(torch.load(os.path.join(config["save_dir"], 'D_agg_mix')))     

        defense_ckpt_path = os.path.join(config["save_dir"], ckpt_path)
        defense_ckpt = torch.load(defense_ckpt_path, map_location=lambda storage, loc: storage)
        load_pretrain(net_attack, defense_ckpt["state_dict"])
        enc_attack.load_state_dict(torch.load(os.path.join(config["save_dir"], encoder_model)))
        dec_attack.load_state_dict(torch.load(os.path.join(config["save_dir"], decoder_model)))

        models = [net, aae_encoder,aae_decoder, net_attack, enc_attack, dec_attack, D_cat, D_gauss, D_agg]
        #aae_sampler.load_state_dict(torch.load(os.path.join(config["save_dir"], 'aae_sampler_mix')))
        if args.resume:
            config["epoch"] = ckpt["epoch"]
            #opt.load_state_dict(ckpt["opt_state"])

    if args.eval:
        # Data loader for evaluation
        dataset = Dataset(config["val_split"], config, train=False)
     
        val_loader = DataLoader(
            dataset,
            batch_size=config["val_batch_size"],
            num_workers=config["val_workers"],
            # sampler=val_sampler,
            shuffle=False,#True,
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
        batch_size=1,#config["batch_size"],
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


    epoch = config["epoch"]



    remaining_epochs = int(np.ceil(config["num_epochs"] - epoch))
    mean = 1.32 #1.2
    std = 0.952 #0.6
    decay = 1
    for i in range(remaining_epochs):
        print('epoch', i)
        if i>0 and i%5 == 0:
            
            decay = decay*0.5
        train(epoch + i, config, train_loader,  models, loss, class_loss,agg_loss, val_loader, mean, std, decay, att_pattern)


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

    cat = np.random.choice(range(n_classes), size = batch_size, p=p)
    cat = np.eye(n_classes)[cat].astype('float32')
    cat = torch.from_numpy(cat)
    return Variable(cat)

def train(epoch, config, train_loader, models, loss, class_loss,agg_loss, val_loader,mean, std,decay, att_pattern):
    #train_loader.sampler.set_epoch(int(epoch))
    print("Training")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') # the original is cuda:0
    net, aae_encoder,aae_decoder, net_attack, enc_attack, dec_attack, D_cat, D_gauss, D_agg = models

    net_attack.eval()
    enc_attack.eval()
    dec_attack.eval()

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

    lr = [decay*5e-4,decay*5e-6,decay*5e-6,decay*1e-5,decay*1e-5]
    optimizers = _get_optimizers(aae_encoder, aae_decoder, D_cat, D_gauss, D_agg, net,lr)
    auto_encoder_optim, G_optim, D_optim, classifier_optim, P_optim,Q_optim, agg_optim = optimizers



    agg_val = torch.tensor([1.2]).to(device)

    mu = math.log(mean) - math.log(1+pow(std,2)/pow(mean,2))/2
    sigma = math.sqrt(math.log(1+pow(std,2)/pow(mean,2)))
    #print(mu,"mu")
    #print(sigma, "sigma")
    log_normal = torch.distributions.log_normal.LogNormal(mu, sigma, validate_args=None)

    if att_pattern == "lat":
        pgd_attack = PGD(net_attack, enc_attack, dec_attack, eps=0.3, alpha=0.01, steps=40, random_start=True,attack_pat=att_pattern)
        threshold = 1.5
    elif att_pattern == "ade":
        pgd_attack = PGD(net_attack, enc_attack, dec_attack, eps=0.2, alpha=0.01, steps=20, random_start=True,attack_pat=att_pattern)
        threshold = 5
    elif att_pattern == "lon":
        pgd_attack = PGD(net_attack, enc_attack, dec_attack, eps=0.3, alpha=0.01, steps=20, random_start=True,attack_pat=att_pattern)
        threshold = 3
    else:
        pgd_attack = PGD(net_attack, enc_attack, dec_attack, eps=0.2, alpha=0.01, steps=20, random_start=True)
        print("the att_pattern should be in one of 'lat', 'ade',and 'lon'")



    #val(config, val_loader, net, aae_encoder, aae_decoder)
    w_decay = 1
    decay_rate = 0.8
    mix_index = 0
    iterations = 2000
    pbar = trange(iterations, unit="samples")
    for i, data in enumerate(train_loader):
        
        epoch += epoch_per_batch
        data = dict(data)
        #print(i)
        pbar.update(1)
        pbar.set_description(f"Training process")

        #pbar.set_postfix(divisors=get_divisors(i))
        
        adv_traj, origin_traj,error, latent= pgd_attack(data)
               
        if error[-1][0] > threshold:
            #print("adv train")
            zero_grad_all(net,aae_decoder, aae_encoder, D_cat, D_gauss)
            actors, actor_idcs, actor_ctrs = net(data)

            latent = aae_encoder(actors)
        
            decoder_out = aae_decoder(latent,actor_idcs,actor_ctrs,actors)

            rot, orig = gpu(data["rot"]), gpu(data["orig"])
            for i in range(len(decoder_out["reg"])):
                decoder_out['reg'][i] = torch.matmul(decoder_out['reg'][i], rot[i]) + orig[i].view(
                    1, 1, 1, -1
                )

            # update regression loss
            loss_out = loss(decoder_out,data)
            
            loss_all = loss_out["loss"]
            loss_all = loss_all*w_decay
            loss_all.backward()        
            auto_encoder_optim.step()


            # update latent loss
            zero_grad_all(net,aae_decoder, aae_encoder, D_cat, D_gauss)
            actors, actor_idcs, actor_ctrs = net(data)
            latent = aae_encoder(actors)
            
            decoder_out = aae_decoder(latent,actor_idcs,actor_ctrs,actors)
        
            latent = decoder_out['latent']
            latent_agg = latent[:,0,-1:]
            latent_cat = latent[:,0,:3]
            #longitudinal 
            agg_loss_value, temp_val = agg_loss(latent_agg,actor_ctrs, data,mean,std)
            agg_val = torch.cat([agg_val,temp_val])

            # lateral
            class_loss_val = class_loss(latent_cat, data)
            semi_loss = agg_loss_value + class_loss_val*5
            semi_loss.backward()
            agg_optim.step()
            
            zero_grad_all(net, aae_decoder, aae_encoder, D_cat, D_gauss)
        

            #######################
            # Discriminator phase
            #######################
            actors, actor_idcs, actor_ctrs = net(data)
            actor_length = actors.size()[0]
            aae_encoder.eval()
            z_real_cat = sample_categorical(actor_length*6, n_classes=3)
            z_real_gauss = Variable(torch.randn(actor_length*6, z_dim))

            z_real_cat = z_real_cat.to(device)
            z_real_gauss = z_real_gauss.to(device)
            z_real_agg = log_normal.sample([actor_length*6,1]).to(device) - mean

            latent = aae_encoder(actors)
            z_fake_cat = latent[:,:,:3].view(actor_length*6, 3)
            z_fake_gauss = latent[:,:,3:-1].view(actor_length*6, 6)
            z_fake_agg = latent[:,:,-1:].view(actor_length*6, 1)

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
            D_loss = D_loss*w_decay
            D_loss.backward(retain_graph=True)
            D_optim.step()


            # Init gradients
            zero_grad_all(net,aae_decoder, aae_encoder, D_cat, D_gauss)
            #######################
            # Generator phase
            #######################
            aae_encoder.train()
            #actors, actor_idcs, actor_ctrs = net(data)
        
            latent = aae_encoder(actors)
            z_fake_cat = latent[:,:,:3].view(actor_length*6, 3)
            z_fake_gauss = latent[:,:,3:-1].view(actor_length*6, 6)
            z_fake_agg = latent[:,:,-1:].view(actor_length*6, 1)
            D_fake_cat = D_cat(z_fake_cat)
            D_fake_gauss = D_gauss(z_fake_gauss)
            D_fake_agg = D_agg(z_fake_agg)

            G_loss = - torch.mean(torch.log(D_fake_cat + epsilon)) - torch.mean(torch.log(D_fake_gauss + epsilon)) - torch.mean(torch.log(D_fake_agg + epsilon))
            G_loss = G_loss*w_decay
            G_loss.backward()
            G_optim.step()

            zero_grad_all(net,aae_decoder, aae_encoder, D_cat, D_gauss)
    

        if i and i%iterations ==0:
            epoch = i/iterations
            save_ckpt(net, config["save_dir"], epoch)
            aae_encoder.save(os.path.join(config["save_dir"], 'encoder_new_mse'+str(epoch)))
            aae_decoder.save(os.path.join(config["save_dir"], 'decoder_new_mse'+str(epoch)))
            D_cat.save(os.path.join(config["save_dir"], 'D_cat_mse'))
            D_gauss.save(os.path.join(config["save_dir"], 'D_gauss_mse'))
            D_agg.save(os.path.join(config["save_dir"], 'D_agg_mse'))

            w_decay = w_decay*decay_rate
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
        #with torch.no_grad():

        adv_traj, origin_traj,error, latent= pgd_attack(data)
        benign_err.append(error[0][0].tolist())
        adv_err.append(error[-1][0].tolist())
        
        if i>0 and i%300 ==0:
            mean_benign_err = np.mean(benign_err)
            mean_adv_err = np.mean(adv_err)
            print("Mean error for benign input: " + str(mean_benign_err) + '\n')
            print("Mean error for adv input: "+str(mean_adv_err))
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
        {"epoch": epoch, "state_dict": state_dict}, #{"epoch": epoch, "state_dict": state_dict, "opt_state": opt.state_dict()},
        os.path.join(save_dir, save_name),
    )

class ADELoss(nn.Module):
    def __init__(self):
        super(ADELoss, self).__init__()
    
    def forward(self,trajs,gts):
        err = torch.sqrt(((trajs - gts) ** 2).sum(2))

        ade1 = err.mean()

        return ade1


if __name__ == "__main__":
    main()
