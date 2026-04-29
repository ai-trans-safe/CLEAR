import torch
import torch.nn as nn
import torch.nn.functional as F
from utils import gpu
import copy
from attack import Attack
import numpy as np


class PGD(Attack):
    r"""
    PGD in the paper 'Towards Deep Learning Models Resistant to Adversarial Attacks'
    [https://arxiv.org/abs/1706.06083]

    Arguments:
        model (nn.Module): model to attack.
        eps (float): maximum perturbation. (Default: 0.3)
        alpha (float): step size. (Default: 2/255)
        steps (int): number of steps. (Default: 40)
        random_start (bool): using random initialization of delta. (Default: True)

    Shape:
        - images: :math:`(N, C, H, W)` where `N = number of batches`, `C = number of channels`,        `H = height` and `W = width`. It must have a range [0, 1].
        - labels: :math:`(N)` where each value :math:`y_i` is :math:`0 \leq y_i \leq` `number of labels`.
        - output: :math:`(N, C, H, W)`.

    Examples::
        >>> attack = torchattacks.PGD(model, eps=8/255, alpha=1/255, steps=40, random_start=True)
        >>> adv_images = attack(images, labels)

    """
    def __init__(self, model,aae_encoder,aae_decoder, eps=0.5,
                 alpha=2/255, steps=40, random_start=True, attack_pat="ade"):
        super().__init__("PGD",model)
        self.eps = eps
        self.alpha = alpha
        self.steps = steps
        self.random_start = random_start
        self._supported_mode = ['default', 'targeted']
        

        self.encoder = aae_encoder
        self.decoder = aae_decoder
        #self.model = model
        self.model.eval()
        self.encoder.eval()
        self.decoder.eval()
        self.threshold = 1
        self.device  = torch.device('cuda' if torch.cuda.is_available() else 'cpu') 
        self.attack_pattern = attack_pat
    def forward(self, origin_data):
        r"""
        Overridden.
        """

        data = copy.deepcopy(origin_data)


        data["feats"]= gpu(data["feats"])
        gts = gpu(data["gt_preds"])
        #print(trajs[0],"orin_trahs")
        rot, orig = gpu(data["rot"]), gpu(data["orig"])
        trajs = [x[0:1] for x in data["feats"]]
        gts = [x[0:1] for x in gts]
        trajs = torch.cat(trajs)#[:,:,:-1]
        gts = torch.cat(gts)
        #print(trajs.size())
        #print(gts.size())
        trajs = trajs.clone().detach().to(self.device)
        gts = gts.clone().detach().to(self.device)
        trajs0 = trajs[:,:,:-1]
        
        pos = torch.zeros(trajs0.size()).to(self.device)
        input_gt = torch.zeros(trajs0.size()).to(self.device)
        #print(feats.size(),"feats size")
        
        for i in range(trajs0.size()[1]):
            pos[:,i] = torch.sum(trajs0[:,:i+1,:],dim=1)

        pos = torch.flip(pos,dims = [1])
        for i in range(trajs0.size()[0]):

            input_gt[i] = torch.matmul(-pos[i],rot[i])+ orig[i].view(1, 2)
            

      

        if self._targeted:
            target_labels = self._get_target_label(trajs, gts)


        # can change to any other kind of attack
        if self.attack_pattern=="ade":
            loss = ADELoss()

            ade = ADELoss()
        elif self.attack_pattern=="lat":
            loss = DirectionLoss()
            ade = DirectionLoss()
        elif self.attack_pattern=="lon":
            loss = LongiLoss()
            ade = LongiLoss()

        #process the input and the loss   
        adv_images = trajs.clone().detach() #input_gt.clone().detach() #trajs.clone().detach()
        
      

        
        if self.random_start:
            # Starting at a uniformly random point
            adv_images = adv_images + torch.empty_like(adv_images).uniform_(-self.eps, self.eps)
            
            adv_images = torch.clamp(adv_images, min=-100, max=100).detach()
            adv_images[:,:,-1] = trajs[:,:,-1]


        mse = []
        latent_list = []
                
        actors, actor_idcs, actor_ctrs = self.model(data)

        latent = self.encoder(actors)
  
        outputs0 = self.decoder(latent,actor_idcs,actor_ctrs,actors)
     
            
            
        # transform prediction to world coordinates
            
        for i in range(len(outputs0["reg"])):
            outputs0['reg'][i] = torch.matmul(outputs0['reg'][i], rot[i]) + orig[i].view(
                1, 1, 1, -1
            )
        latent = [x[0:1]for x in outputs0["latent1"]]
        outputs0= [x[0:1]for x in outputs0["reg"]]
        
        outputs0 = torch.cat(outputs0)[:,0]
        
        
        latent = torch.cat(latent)[:,0]
        mse.append([ade(outputs0,gts).detach().cpu()])
        latent_list.append(latent.detach())
        trajs_output = trajs.detach().cpu().numpy()[:,:,:-1]
        for step in range(self.steps):
            adv_images.requires_grad = True
            


            for i in range(len(data["feats"])):

                data["feats"][i][0] = adv_images[i]

            actors, actor_idcs, actor_ctrs = self.model(data)

            latent = self.encoder(actors)
  
            outputs = self.decoder(latent,actor_idcs,actor_ctrs,actors)
            
            
            # transform prediction to world coordinates
            
            for i in range(len(outputs["reg"])):
                outputs['reg'][i] = torch.matmul(outputs['reg'][i], rot[i]) + orig[i].view(
                    1, 1, 1, -1
                )


            latent = [x[0:1]for x in outputs["latent1"]]
            outputs = [x[0:1]for x in outputs["reg"]]
            latent = torch.cat(latent)[:,0]
            
            outputs = torch.cat(outputs)[:,0]

            # Calculate loss
            if self._targeted:
                cost = -loss(outputs, target_labels)
            else:
                cost = loss(outputs, gts)
            if  step == self.steps-1:
                ade_loss = ade(outputs,gts)
                mse.append([ade_loss.detach().cpu()])
                latent_list.append(latent.detach())

            
            # Update adversarial images
            grad = torch.autograd.grad(cost, adv_images,
                                       retain_graph=False, create_graph=False)[0]
            #print(grad,"grad")
            adv_images = adv_images.detach() + self.alpha*grad.sign()
            delta = torch.clamp(adv_images - trajs, min=-self.eps, max=self.eps)

            adv_images = torch.clamp(trajs+ delta, min=-100, max=100).detach()
            
            adv_images[:,:,-1] = trajs[:,:,-1]
            
            adv_trajs0  = adv_images[:,:,:-1]
            pos = torch.zeros(adv_trajs0.size()).to(self.device)
            adv_trajs = torch.zeros(adv_trajs0.size()).to(self.device)
            #print(feats.size(),"feats size")
            
            for i in range(adv_trajs0.size()[1]):
                pos[:,i] = torch.sum(adv_trajs0[:,:i+1,:],dim=1)
            
            

            pos = torch.flip(pos,dims = [1])
            for i in range(adv_trajs0.size()[0]):
                adv_trajs[i] = torch.matmul(-pos[i],rot[i])+ orig[i].view(1, 2)
            
            distance = torch.sqrt(((adv_trajs - input_gt) ** 2).sum(2))

            
            max_dis = torch.max(distance).data
            if max_dis > self.threshold:
                coef = self.threshold/max_dis
                delta = delta*coef
                adv_images = torch.clamp(trajs + delta, min=-100, max=100).detach()
            
            

        for i in range(len(data["feats"])):
            origin_data["feats"][i][0] = adv_images.clone().detach().cpu()[i]
        
        rot, orig = data["rot"], data["orig"]
        trajs_output = trajs.detach().cpu().numpy()[:,:,:-1]
        adv_output = adv_images.detach().cpu().numpy()[:,:,:-1]
        pos = np.zeros(trajs_output.shape)
        adv_pos = np.zeros(trajs_output.shape)
        for i in range(trajs_output.shape[1]):
            pos[:,i] = np.sum(trajs_output[:,:i+1,:],axis=1)
            adv_pos[:,i] = np.sum(adv_output[:,:i+1,:],axis=1)
            
        for i in range(trajs_output.shape[0]):
            trajs_output[i] = np.matmul(-pos[i,::-1],rot[i])+ orig[i].reshape(-1, 2)
            adv_output[i] = np.matmul(-adv_pos[i,::-1],rot[i])+ orig[i].reshape(-1, 2)

    

        return adv_output,trajs_output, mse, latent_list






class DirectionLoss(nn.Module):
    def __init__(self):
        super(DirectionLoss, self).__init__()
        self.mse = nn.MSELoss()
    def forward(self, trajs, gts):

        gt_dis = []
        pred_dis = []



        gt_vec = gts[:,1:] - gts[:,:-1]
        orth_gt_vec = torch.empty_like(gt_vec)


        # -n,m: left
        orth_gt_vec[:,:,0] = gt_vec[:,:,1]
        orth_gt_vec[:,:,1] = -gt_vec[:,:,0]

        orth_norm = torch.norm(orth_gt_vec, dim=2).unsqueeze(2)

        orth_gt_vec = orth_gt_vec/orth_norm

        #make nan to zero
        orth_gt_vec[orth_gt_vec != orth_gt_vec] = 0
        #print(orth_gt_vec,"orth_vector")
        left_loss = torch.sum((trajs[:,1:] - gts[:,1:]) * orth_gt_vec, dim =2)
        max_dev = torch.mean(torch.max(left_loss,dim=1)[0].data)
        left_loss = torch.mean(left_loss,dim = 1)
        return left_loss


class ADELoss(nn.Module):
    def __init__(self):
        super(ADELoss, self).__init__()
    
    def forward(self,trajs,gts):
        err = torch.sqrt(((trajs - gts) ** 2).sum(2))
        max_dev = torch.max(err)
        ade1 = err.mean()

        return ade1

class FDELoss(nn.Module):
    def __init__(self):
        super(FDELoss, self).__init__()
    
    def forward(self,trajs,gts):
        err = torch.sqrt(((trajs - gts) ** 2).sum(2))

        fde = err[:, -1].mean()

        return fde  


class LongiLoss(nn.Module):
    def __init__(self):
        super(LongiLoss, self).__init__()
        self.mse = nn.MSELoss()
    def forward(self, trajs, gts):
        
        gt_dis = []
        pred_dis = []
        gt_vec = gts[:,1:] - gts[:,:-1]
        long_gt_vec = torch.empty_like(gt_vec)

        long_gt_vec[:,:,0] = gt_vec[:,:,0]
        long_gt_vec[:,:,1] = gt_vec[:,:,1]

        long_norm = torch.norm(long_gt_vec, dim=2).unsqueeze(2)

        long_gt_vec = long_gt_vec/long_norm
        long_gt_vec[long_gt_vec != long_gt_vec] = 0
        forward_loss = torch.sum((trajs[:,1:] - gts[:,1:]) * long_gt_vec, dim =2)
        max_dev = torch.mean(torch.max(forward_loss,dim=1)[0].data)
        forward_loss = torch.mean(forward_loss,dim = 1)
        forward_loss = torch.mean(forward_loss)
        return forward_loss




            
            

            


