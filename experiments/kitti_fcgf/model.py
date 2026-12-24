from vfmunsupreg.modules.fcgf import ResUNetBN2C


def create_model():
    return ResUNetBN2C(in_channels=1, out_channels=32, bn_momentum=0.05)
