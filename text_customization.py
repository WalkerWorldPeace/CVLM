import argparse
from vqgan_clip.grad import *
from vqgan_clip.helpers import *
from vqgan_clip.masking import *
from vqgan_clip.optimizers import *
from tqdm import tqdm
import os
from omegaconf import OmegaConf
from taming.models import cond_transformer, vqgan
import torch
from torch import nn, optim
from torchvision.transforms import functional as TF
torch.backends.cudnn.benchmark = False
from CLIP import clip
import numpy as np
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
from packaging import version
from utils import *
from name import *
from torchvision import transforms
# Supress warnings
import warnings

warnings.filterwarnings('ignore')

default_image_size = 224  # >12GB VRAM

def parse():
    vq_parser = argparse.ArgumentParser(description='Image generation using VQGAN+CLIP')

    vq_parser.add_argument("-aug", "--augments", nargs='+', action='append', type=str,
                           choices=['Hf', 'Ji', 'Sh', 'Pe', 'Ro', 'Af', 'Et', 'Ts', 'Er'],
                           help="Enabled augments (latest vut method only)", default=[['Hf','Af', 'Pe', 'Ji', 'Er']],
                           dest='augments')
    vq_parser.add_argument("-batch", "--batch_size", type=int, help="batchsize", default=8, dest='batch')
    vq_parser.add_argument("-cd", "--cuda_device", type=str, help="Cuda device to use", default="cuda:0",
                           dest='cuda_device')
    vq_parser.add_argument("-ckpt", "--vqgan_checkpoint", type=str, help="VQGAN checkpoint",
                           default=f'checkpoints/vqgan_imagenet_f16_16384.ckpt',
                           dest='vqgan_checkpoint')
    vq_parser.add_argument("-conf", "--vqgan_config", type=str, help="VQGAN config",
                           default=f'checkpoints/vqgan_imagenet_f16_16384.yaml', dest='vqgan_config')
    vq_parser.add_argument("-cutm", "--cut_method", type=str, help="Cut method", choices=['original', 'latest'],
                           default='latest', dest='cut_method')
    vq_parser.add_argument("-cutp", "--cut_power", type=float, help="Cut power", default=1., dest='cut_pow')
    vq_parser.add_argument("-cuts", "--num_cuts", type=int, help="Number of cuts", default=32, dest='cutn')
    vq_parser.add_argument("-d", "--deterministic", action='store_true', help="Enable cudnn.deterministic?",
                           dest='cudnn_determinism')
    vq_parser.add_argument("-i", "--iterations", type=int, help="Number of iterations", default=400,
                           dest='max_iterations')
    vq_parser.add_argument("-ii", "--init_image", type=str, help="Initial image", default=None, dest='init_image')
    vq_parser.add_argument("-in", "--init_noise", type=str, help="Initial noise image (pixels or gradient)",
                           default=None, dest='init_noise')
    vq_parser.add_argument("-ip", "--image_prompts", type=str, help="Image prompts / target image", default=[],
                           dest='image_prompts')
    vq_parser.add_argument("-iw", "--init_weight", type=float, help="Initial weight", default=0.005, dest='init_weight')
    vq_parser.add_argument("-lr", "--learning_rate", type=float, help="Learning rate", default=0.1, dest='step_size')
    vq_parser.add_argument("-m", "--clip_model", type=str, help="CLIP model (e.g. ViT-B/32, RN50)",
                           default='ViT-B/32', dest='clip_model')
    vq_parser.add_argument("-nps", "--noise_prompt_seeds", nargs="*", type=int, help="Noise prompt seeds", default=[],
                           dest='noise_prompt_seeds')
    vq_parser.add_argument("-npw", "--noise_prompt_weights", nargs="*", type=float, help="Noise prompt weights",
                           default=[], dest='noise_prompt_weights')
    vq_parser.add_argument("-o", "--output", type=str, help="Output filename", default="output.png", dest='output')
    vq_parser.add_argument("-opt", "--optimiser", type=str, help="Optimiser",
                           choices=['Adam', 'AdamW', 'Adagrad', 'Adamax', 'DiffGrad', 'AdamP', 'RAdam', 'RMSprop'],
                           default='Adam', dest='optimiser')
    vq_parser.add_argument("-p", "--prompts", type=str, help="Text prompts", default='', dest='prompts')
    vq_parser.add_argument("-s", "--size", nargs=2, type=int, help="Image size (width height) (default: %(default)s)",
                           default=[default_image_size, default_image_size], dest='size')
    vq_parser.add_argument("-sd", "--seed", type=int, help="Seed", default=42, dest='seed')
    vq_parser.add_argument("-se", "--save_every", type=int, help="Save image iterations", default=399,
                           dest='display_freq')
    vq_parser.add_argument("-zs", "--zoom_start", type=int, help="Zoom start iteration", default=0, dest='zoom_start')
    vq_parser.add_argument("-zsc", "--zoom_scale", type=float, help="Zoom scale %", default=0.99, dest='zoom_scale')
    vq_parser.add_argument("-zse", "--zoom_save_every", type=int, help="Save zoom image iterations", default=10,
                           dest='zoom_frequency')
    vq_parser.add_argument("-zsx", "--zoom_shift_x", type=int, help="Zoom shift x (left/right) amount in pixels",
                           default=0, dest='zoom_shift_x')
    vq_parser.add_argument("-zsy", "--zoom_shift_y", type=int, help="Zoom shift y (up/down) amount in pixels",
                           default=0, dest='zoom_shift_y')
    vq_parser.add_argument("-ds", "--dataset", type=str, default='imagenet', dest='dataset')
    vq_parser.add_argument("-num_pcls", "--num_perclass", type=int, default=16, dest='num_perclass')
    vq_parser.add_argument("-pe", "--prompt_epoch", type=int, default=20, dest='prompt_epoch')
    vq_parser.add_argument("-pb", "--prompt_batch", type=int, default=64, dest='prompt_batch')
    vq_parser.add_argument("-els", "--entro_loss_scale", type=float, default=0.05, dest='entro_loss_scale')

    args = vq_parser.parse_args()

    torch.backends.cudnn.deterministic = args.cudnn_determinism

    # Split text prompts using the pipe character (weights are split later)
    if args.prompts:
        # For stories, there will be many phrases
        story_phrases = [phrase.strip() for phrase in args.prompts.split("^")]

        # Make a list of all phrases
        all_phrases = []
        for phrase in story_phrases:
            all_phrases.append(phrase.split("|"))

        # First phrase
        args.prompts = all_phrases[0]

    # Split target images using the pipe character (weights are split later)
    if args.image_prompts:
        args.image_prompts = args.image_prompts.split("|")
        args.image_prompts = [image.strip() for image in args.image_prompts]

    return args


class Prompt(nn.Module):
    def __init__(self, embed, weight=1., stop=float('-inf')):
        super().__init__()
        self.register_buffer('embed', embed)
        self.register_buffer('weight', torch.as_tensor(weight))
        self.register_buffer('stop', torch.as_tensor(stop))

    def forward(self, input):
        input_normed = F.normalize(input.unsqueeze(1), dim=2)
        embed_normed = F.normalize(self.embed.unsqueeze(0), dim=2)
        dists = input_normed.sub(embed_normed).norm(dim=2).div(2).arcsin().pow(2).mul(2)
        dists = dists * self.weight.sign()
        return self.weight.abs() * replace_grad(dists, torch.maximum(dists, self.stop)).mean()


# NR: Split prompts and weights
def split_prompt(prompt):
    vals = prompt.rsplit(':', 2)
    vals = vals + ['', '1', '-inf'][len(vals):]
    return vals[0], float(vals[1]), float(vals[2])


def load_vqgan_model(config_path, checkpoint_path):
    global gumbel
    gumbel = False
    config = OmegaConf.load(config_path)
    if config.model.target == 'taming.models.vqgan.VQModel':
        model = vqgan.VQModel(**config.model.params)
        model.eval().requires_grad_(False)
        model.init_from_ckpt(checkpoint_path)
    elif config.model.target == 'taming.models.vqgan.GumbelVQ':
        model = vqgan.GumbelVQ(**config.model.params)
        model.eval().requires_grad_(False)
        model.init_from_ckpt(checkpoint_path)
        gumbel = True
    elif config.model.target == 'taming.models.cond_transformer.Net2NetTransformer':
        parent_model = cond_transformer.Net2NetTransformer(**config.model.params)
        parent_model.eval().requires_grad_(False)
        parent_model.init_from_ckpt(checkpoint_path)
        model = parent_model.first_stage_model
    else:
        raise ValueError(f'unknown model type: {config.model.target}')
    del model.loss
    return model


# Vector quantize
def synth(z):
    if gumbel:
        z_q = vector_quantize(z.movedim(1, 3), model.quantize.embed.weight).movedim(3, 1)
    else:
        z_q = vector_quantize(z.movedim(1, 3), model.quantize.embedding.weight).movedim(3, 1)
    return clamp_with_grad(model.decode(z_q).add(1).div(2), 0, 1)


@torch.inference_mode()
def checkin(i, losses):
    losses_str = ', '.join(f'{loss.item():g}' for loss in losses)
    tqdm.write(f'i: {i}, loss: {sum(losses).item():g}, losses: {losses_str}')
    out = synth(z)
    path = os.path.join(root, cls, style)
    if not os.path.exists(path):
        os.makedirs(path)
    for i, img_tensor in enumerate(out):
        img_pil = TF.to_pil_image(img_tensor.cpu())
        output_path = os.path.join(path, f"{i}_{id}.png")
        img_pil.save(output_path)


def ascend_txt(cls_id):
    global i
    out = synth(z)
    iii = perceptor.encode_image(normalize(make_cutouts(out))).float()
    result = []

    if args.init_weight:
        # result.append(F.mse_loss(z, z_orig) * args.init_weight / 2)
        result.append(F.mse_loss(z, torch.zeros_like(z_orig)) * ((1 / torch.tensor(i * 2 + 1)) * args.init_weight) / 2)

    for prompt in pMs:
        result.append(prompt(iii))

    image_embed = F.normalize(iii, p=2, dim=1)
    logits = perceptor.logit_scale.exp() * image_embed @ all_cls_tokens.t()
    output_prob = logits.softmax(dim=-1)
    output_entropy = (output_prob * torch.log(output_prob)).sum(dim=1).mean()
    targets = torch.full((logits.size(0),), cls_id, dtype=torch.long, device=device)
    loss2 = F.cross_entropy(logits, targets) + args.entro_loss_scale * output_entropy
    result.append(loss2)

    return result  # return loss


def train(i, cls_id):
    opt.zero_grad(set_to_none=True)
    lossAll = ascend_txt(cls_id)

    if i % args.display_freq == 0:
        checkin(i, lossAll)

    loss = sum(lossAll)
    loss.backward()
    opt.step()

    # with torch.no_grad():
    with torch.inference_mode():
        z.copy_(z.maximum(z_min).minimum(z_max))


if __name__ == '__main__':

    args = parse()
    # prepare the model
    device = torch.device(args.cuda_device)
    cuda_id = args.cuda_device[-1]
    model = load_vqgan_model(args.vqgan_config, args.vqgan_checkpoint).to(device)
    jit = True if version.parse(torch.__version__) < version.parse('1.8.0') else False
    perceptor = clip.load(args.clip_model, device=device, jit=jit)[0].eval().requires_grad_(False).to(device)

    ## prepare the datapool
    root = os.path.join("datapool", args.dataset)
    if args.dataset == 'caltech101':
        cls_list = caltech_name
        class_num = len(cls_list)
        prompts = [f"a photo of a {cls}." for cls in cls_list]
    elif args.dataset == 'oxford_flowers':
        cls_list = flower_name
        cls_list = [cls.replace('_', ' ') for cls in cls_list]
        class_num = len(cls_list)
        prompts = [f"a photo of a {cls}, a type of flower." for cls in cls_list]
    elif args.dataset == 'imagenet':
        cls_list = imagenet_list1
        class_num = len(cls_list)
        prompts = [f"a photo of a {cls}." for cls in cls_list]

    ## prepare the cls_embed
    all_cls_tokens = perceptor.encode_text(clip.tokenize(prompts).to(device)).float()
    all_cls_tokens = F.normalize(all_cls_tokens, p=2, dim=1)

    ## prepare the style initialization
    style_template = []
    for style in style_name:
        txt = clip.tokenize(style)[:, 1].to(device)
        style_token = perceptor.encode_token(txt)[0]
        style_template.append(style_token)
    style_template_tensor = torch.stack(style_template)

    style_count = style_template_tensor.size(0)
    total_samples = class_num * args.num_perclass
    initial_embeddings_list = []
    indices = []
    for _ in range((total_samples + class_num - 1) // class_num):
        for style_index in range(style_count):
            style_embedding = style_template_tensor[style_index].unsqueeze(0)
            repeated_style_embeddings = style_embedding.repeat(class_num, 1)
            initial_embeddings_list.append(repeated_style_embeddings)
            indices.extend([style_index] * class_num)
            if len(initial_embeddings_list) * class_num >= total_samples:
                break
    initial_embeddings = torch.cat(initial_embeddings_list, dim=0)[:total_samples]
    optimizable_vector = nn.Parameter(initial_embeddings)
    optimizer = optim.SGD([optimizable_vector], lr=0.01)

    ## prepare the prompts
    for epoch in range(args.prompt_epoch):
        ids, style_vectors = select_random_samples(args.prompt_batch, optimizable_vector, class_num)
        all_cls_embedding = []
        positive_all_cls_embedding = []
        loss = 0
        for id, style_vector in zip(ids, style_vectors):
            cls = cls_list[id.item()]
            # cls = ' '.join(cls.split(' ')[1:])
            prompt = f"{cls} in the style of"
            txt = clip.tokenize(prompt).to(device)
            eot = txt.argmax(dim=-1)
            cls_token = perceptor.encode_token(txt)  # [B,77,512]
            cls_token[:, eot] = style_vector
            cls_embedding = perceptor.text_embedding(cls_token, eot)
            all_cls_embedding.append(cls_embedding)

            positive_prompt = cls + " " + shuffle_text("in the style of")
            positive_txt = clip.tokenize(positive_prompt).to(device)
            positive_cls_token = perceptor.encode_token(positive_txt)  # [B,77,512]
            positive_cls_token[:, eot] = style_vector
            positive_cls_embedding = perceptor.text_embedding(positive_cls_token, eot)
            positive_all_cls_embedding.append(positive_cls_embedding)
        for id in range(len(all_cls_embedding)):
            loss += contrastive_loss((all_cls_embedding[id], positive_all_cls_embedding[id]),
                                     [x for j, x in enumerate(all_cls_embedding) if j != id])
        loss = loss / args.prompt_batch
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    optimizable_vector = optimizable_vector.detach()

    # Cutout class options:
    cut_size = perceptor.visual.input_resolution
    f = 2**(model.decoder.num_resolutions - 1)
    if args.cut_method == 'latest':
        make_cutouts = MakeCutouts(args, cut_size, args.cutn)
    elif args.cut_method == 'original':
        make_cutouts = MakeCutoutsOrig(args, cut_size, args.cutn)
    toksX, toksY = args.size[0] // f, args.size[1] // f
    sideX, sideY = toksX * f, toksY * f

    if gumbel:
        e_dim = 256
        n_toks = model.quantize.n_embed
        z_min = model.quantize.embed.weight.min(dim=0).values[None, :, None, None]
        z_max = model.quantize.embed.weight.max(dim=0).values[None, :, None, None]
    else:
        e_dim = model.quantize.e_dim
        n_toks = model.quantize.n_e
        z_min = model.quantize.embedding.weight.min(dim=0).values[None, :, None, None]
        z_max = model.quantize.embedding.weight.max(dim=0).values[None, :, None, None]

    normalize = transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                                     std=[0.26862954, 0.26130258, 0.27577711])
    # Output for the user
    print('Using device:', device)
    print('Optimising using:', args.optimiser)
    if args.seed is None:
        seed = torch.seed()
    else:
        seed = args.seed
    torch.manual_seed(seed)
    print('Using seed:', seed)

    ## generate dataset
    for id in range(optimizable_vector.size(0)):
        style_token = optimizable_vector[id]
        style = style_name[indices[id]]
        cls = cls_list[id % class_num]
        cls_id = id % class_num

        prompt = f"a {cls} in the style of {style}."
        txt = clip.tokenize(prompt).to(device)
        eot = txt.argmax(dim=-1)
        cls_token = perceptor.encode_token(txt)  # [B,77,512]
        cls_token[:, eot] = style_token
        embed = perceptor.text_embedding(cls_token, eot).float()


        one_hot = F.one_hot(torch.randint(n_toks, [args.batch, toksY * toksX], device=device), n_toks).float()
        if gumbel:
            z = one_hot @ model.quantize.embed.weight
        else:
            z = one_hot @ model.quantize.embedding.weight
        z = z.view([-1, toksY, toksX, e_dim]).permute(0, 3, 1, 2)

        z_orig = z.clone()
        z.requires_grad_(True)
        pMs = []
        txt, weight, stop = split_prompt(prompt)
        pMs.append(Prompt(embed, weight, stop).to(device))

        # Set the optimiser
        opt, z = get_opt(args.optimiser, z, args.step_size)

        i = 0 # Iteration counter
        with tqdm() as pbar:
            while i < args.max_iterations:
                train(i, cls_id)
                i += 1
                pbar.update()

        print("done")
