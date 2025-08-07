import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torchvision.models import resnet18
from torch.utils.data import DataLoader, ConcatDataset, WeightedRandomSampler
from CLIP import clip
from torch.nn import functional as F
from torchvision.transforms import functional as TF
from PIL import Image
import os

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

directory = '/path/to/caltech101_4shot'
dataset1 = datasets.ImageFolder(root='datapool_image/caltech101', transform=train_transform)
dataset2 = datasets.ImageFolder(root=directory, transform=train_transform)
dataset = ConcatDataset([dataset1, dataset2])
dataset1_len = len(dataset1)
dataset2_len = len(dataset2)
weights = [1] * dataset1_len + [10] * dataset2_len
sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
dataloader = DataLoader(dataset, batch_size=batch_size, sampler=sampler, num_workers=12)

test_dataset = datasets.ImageFolder(root='/path/to/caltech101', transform=test_transform)
test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

class_to_idx = dataset1.class_to_idx
print("DataLoader classes:", dataset1.class_to_idx)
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
        self.fc = nn.Linear(512, num_classes)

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

resnet_model = ResNet18(num_classes).to(device)

criterion = nn.KLDivLoss(reduction='batchmean')
for param in resnet_model.parameters():
    param.requires_grad = False
for param in resnet_model.fc.parameters():
    param.requires_grad = True
optimizer = optim.SGD(resnet_model.fc.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4)

## image embeddings
normalize = transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                                 std=[0.26862954, 0.26130258, 0.27577711])
proto_embeddings = []
for category in cls_list:
    category_dir = os.path.join(directory, category)
    batch_images = []
    for image_filename in os.listdir(category_dir):
        path = os.path.join(category_dir, image_filename)
        img = Image.open(path).convert('RGB')
        img = img.resize((224, 224), Image.ANTIALIAS)
        img_tensor = TF.to_tensor(img).unsqueeze(0)
        batch_images.append(img_tensor)
    batch = torch.cat(batch_images, dim=0).to(device)
    embed = clip_model.encode_image(normalize(batch)).float()
    proto_embeddings.append(torch.mean(embed, dim=0, keepdim=True))
all_cls_tokens = torch.squeeze(torch.stack(proto_embeddings), dim=1)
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
