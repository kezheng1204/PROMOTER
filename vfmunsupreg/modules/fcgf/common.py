import MinkowskiEngine as ME


def get_norm(channels, bn_momentum=0.05, D=3):
    return ME.MinkowskiBatchNorm(channels, momentum=bn_momentum)
