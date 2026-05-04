import timm

# Phase 04 will use timm's forward_features + global pooling for CKA probe features.
def build_student(name, num_classes):
    return timm.create_model(name, pretrained=False, num_classes=num_classes)
