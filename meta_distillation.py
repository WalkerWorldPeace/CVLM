import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torchvision.models import resnet18
from torch.utils.data import Dataset, DataLoader
from transformers import ViTFeatureExtractor, ViTForImageClassification, ViTConfig
from CLIP import clip
from torch.nn import functional as F
from PIL import Image
import os
import numpy as np

class StyledImageFolder(Dataset):
    def __init__(self, root_dir, style, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.image_paths = []
        self.labels = []
        self.label_to_index = {}

        # Walk through each directory and assign indices to labels
        label_id = 0
        for label_dir in sorted(os.listdir(root_dir)):
            label_path = os.path.join(root_dir, label_dir, style)
            if os.path.isdir(label_path):
                if label_dir not in self.label_to_index:
                    self.label_to_index[label_dir] = label_id
                    label_id += 1
                for image_name in os.listdir(label_path):
                    self.image_paths.append(os.path.join(label_path, image_name))
                    self.labels.append(self.label_to_index[label_dir])

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        image = Image.open(image_path).convert('RGB')
        label = self.labels[idx]

        if self.transform:
            image = self.transform(image)

        return image, label

    def __len__(self):
        return len(self.image_paths)


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
batch_size = 32

train_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomCrop(224),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                         std=[0.26862954, 0.26130258, 0.27577711])
])

test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                         std=[0.26862954, 0.26130258, 0.27577711])
])

dataset = datasets.ImageFolder(root='datapool/imagenet', transform=train_transform)
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
style_name = [
    "photo", "pattern", "natural", "picture",
    "view", "image", "figure", "profile",
    "illustration", "photorealism", "realistic", "digital",
    "daguerreotype", "expressionism", "longexposure", "isometric",
]

data_loaders = []
for style in style_name:
    styled_dataset = StyledImageFolder(
        root_dir='datapool/imagenet',
        style=style,
        transform=train_transform
    )

    styled_dataloader = DataLoader(
        styled_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2
    )
    data_loaders.append(styled_dataloader)
batch_number = min(len(loader) for loader in data_loaders)

test_dataset = datasets.ImageFolder(root='/path/to/imagenet/', transform=test_transform)
test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

class_to_idx = dataset.class_to_idx
print("DataLoader classes:", dataset.class_to_idx)
print("Test classes:", test_dataset.class_to_idx)
cls_list = sorted(class_to_idx, key=class_to_idx.get)
num_classes = len(cls_list)

# Teacher model
clip_model, _ = clip.load("ViT-B/32", device=device)
clip_model.eval()

# Student model
class ResNet18(nn.Module):
    def __init__(self, num_classes):
        super(ResNet18, self).__init__()
        self.resnet_base = resnet18(pretrained=True)
        self.resnet_base.fc = nn.Identity()
        self.features = nn.Sequential(*list(self.resnet_base.children())[:-1])
        self.fc = nn.Linear(512, num_classes)  # Ensure that the in_features here match the output of the features

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

    def forward_feature(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return x

    def forward_logit(self, x):
        x = self.fc(x)
        return x

    def forward_meta(self, image, meta_loss, meta_step_size=0.001):
        # Step 1: Compute gradients from meta_loss
        params = list(self.features.parameters()) + list(self.fc.parameters())
        params = [p for p in params if p.requires_grad]
        grads = torch.autograd.grad(meta_loss, params, create_graph=True)

        # Step 2: Apply gradient updates to the parameters
        original_params = {param: param.clone() for param in params}
        for param, grad in zip(params, grads):
            param.data -= meta_step_size * grad

        # Step 3: Perform a forward pass with updated parameters
        output = self.forward(image)

        # Step 4: Restore original parameters
        for param, original_param in zip(params, original_params.values()):
            param.data = original_param.data

        return output


class Vit(nn.Module):
    def __init__(self, num_classes):
        super(Vit, self).__init__()
        self.vit_base = ViTForImageClassification(ViTConfig())
        self.features = self.vit_base.vit
        self.fc = nn.Linear(self.vit_base.config.hidden_size, num_classes)

    def forward(self, x):
        outputs = self.features(x)
        x = outputs.last_hidden_state[:, 0]
        x = self.fc(x)
        return x

    def forward_feature(self, x):
        outputs = self.features(x)
        x = outputs.last_hidden_state
        return x

    def forward_logit(self, x):
        x = self.fc(x)
        return x

    def forward_meta(self, image, meta_loss, meta_step_size=0.001):
        # Step 1: Compute gradients from meta_loss
        params = list(self.features.parameters()) + list(self.fc.parameters())
        params = [p for p in params if p.requires_grad]
        grads = torch.autograd.grad(meta_loss, params, create_graph=True)

        # Step 2: Apply gradient updates to the parameters
        original_params = {param: param.clone() for param in params}
        for param, grad in zip(params, grads):
            param.data -= meta_step_size * grad

        # Step 3: Perform a forward pass with updated parameters
        output = self.forward(image)

        # Step 4: Restore original parameters
        for param, original_param in zip(params, original_params.values()):
            param.data = original_param.data

        return output

resnet_model = ResNet18(num_classes).to(device)

criterion = nn.KLDivLoss(reduction='batchmean')
for param in resnet_model.parameters():
    param.requires_grad = False
for param in resnet_model.fc.parameters():
    param.requires_grad = True
optimizer = optim.SGD(resnet_model.fc.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4)

## text embeddings
prompts = [f"a photo of a {cls}" for cls in cls_list]
all_cls_tokens = clip_model.encode_text(clip.tokenize(prompts).to(device)).float()
all_cls_tokens = F.normalize(all_cls_tokens, p=2, dim=1)
resnet_model.fc.weight.data.copy_(all_cls_tokens)
resnet_model.fc.bias.data.fill_(0)

def train(dataloader, student_model, teacher_model, criterion, optimizer):
    student_model.eval()
    for epoch in range(50):
        total_loss = 0
        correct_student = 0
        correct_teacher = 0
        total = 0
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            with torch.no_grad():
                image_features = teacher_model.encode_image(images).float()
                image_features = F.normalize(image_features, p=2, dim=1)
                logits_teacher = teacher_model.logit_scale.exp() * image_features @ all_cls_tokens.t()
                _, predicted_teacher = torch.max(logits_teacher, dim=1)
                correct_teacher += (predicted_teacher == labels).sum().item()

            logits_student = student_model(images)
            distillation_loss = criterion(F.log_softmax(logits_student, dim=1), F.softmax(logits_teacher, dim=1))
            loss = distillation_loss
            total_loss += loss.item()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            _, predicted_student = torch.max(logits_student, dim=1)
            correct_student += (predicted_student == labels).sum().item()
            total += labels.size(0)

        avg_loss = total_loss / len(dataloader)
        accuracy_student = 100 * correct_student / total
        accuracy_teacher = 100 * correct_teacher / total
        print(
            f'Epoch {epoch + 1}, Loss: {avg_loss:.4f}, Student Accuracy: {accuracy_student:.2f}%, Teacher Accuracy: {accuracy_teacher:.2f}%')

    for param in student_model.parameters():
        param.requires_grad = True
    optimizer = optim.SGD(student_model.parameters(), lr=0.001, momentum=0.9, weight_decay=1e-4)

    student_model.train()
    for epoch in range(50):
        iterators = [iter(loader) for loader in data_loaders]
        total_loss = 0
        correct_student = 0
        correct_teacher = 0
        total = 0
        for batch_id in range(batch_number):
            index_val = np.random.choice(a=np.arange(len(data_loaders)), size=1)[0]
            meta_train_loss = 0.0

            # Perform training updates on all but one selected validation style
            for index, data_iter in enumerate(iterators):
                if index == index_val:  # Skip the chosen validation set
                    continue
                images_train, labels_train = next(data_iter)
                images_train, labels_train = images_train.to(device), labels_train.to(device)

                # Generate teacher model predictions
                with torch.no_grad():
                    image_features = teacher_model.encode_image(images_train).float()
                    image_features = F.normalize(image_features, p=2, dim=1)
                    logits_teacher = teacher_model.logit_scale.exp() * image_features @ all_cls_tokens.t()

                # Student forward pass using meta-learning
                logits_student = student_model(images_train)
                distillation_loss = criterion(F.log_softmax(logits_student, dim=1), F.softmax(logits_teacher, dim=1))
                loss = distillation_loss
                meta_train_loss += loss
            meta_train_loss = meta_train_loss / 15
            # Perform validation on the selected style
            images_val, labels_val = next(iterators[index_val])
            images_val, labels_val = images_val.to(device), labels_val.to(device)

            # Validate with temporarily adapted parameters
            with torch.no_grad():
                image_features = teacher_model.encode_image(images_val).float()
                image_features = F.normalize(image_features, p=2, dim=1)
                logits_teacher = teacher_model.logit_scale.exp() * image_features @ all_cls_tokens.t()
                _, predicted_teacher = torch.max(logits_teacher, dim=1)
                correct_teacher += (predicted_teacher == labels_val).sum().item()
            outputs_val = student_model.forward_meta(images_val, meta_loss=meta_train_loss)
            distillation_loss = criterion(F.log_softmax(outputs_val, dim=1), F.softmax(logits_teacher, dim=1))
            meta_val_loss = distillation_loss

            # Combine losses and backpropagate
            total_meta_loss = meta_train_loss + meta_val_loss
            total_loss += total_meta_loss.item()

            optimizer.zero_grad()
            total_meta_loss.backward()
            optimizer.step()

            # Accuracy calculation for reporting
            _, predicted_student = torch.max(outputs_val, dim=1)
            correct_student += (predicted_student == labels_val).sum().item()
            total += labels_val.size(0)

        avg_loss = total_loss / batch_number
        accuracy_student = 100 * correct_student / total
        accuracy_teacher = 100 * correct_teacher / total
        print(
            f'Epoch {epoch + 1}, Loss: {avg_loss:.4f}, Student Accuracy: {accuracy_student:.2f}%, Teacher Accuracy: {accuracy_teacher:.2f}%')

    student_model.eval()
    evaluate(student_model, test_dataloader)


def evaluate(model, dataloader):
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, dim=1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    accuracy = 100 * correct / total
    print(f'Test Accuracy: {accuracy:.2f}%')

train(dataloader, resnet_model, clip_model, criterion, optimizer)