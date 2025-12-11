import torch
import torch.nn as nn
class BasicConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1):
        super(BasicConvBlock, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation, bias=False)
        self.norm = nn.GroupNorm(num_groups=4, num_channels=out_channels)  # GN 极其稳定

    def forward(self, x):
        return self.norm(self.conv(x))

class LargeKernelConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super(LargeKernelConvBlock, self).__init__()

        self.dw_conv = nn.Conv2d(in_channels, in_channels, kernel_size,
                                 padding=kernel_size // 2, groups=in_channels, bias=False)

        self.pw_conv = nn.Conv2d(in_channels, out_channels, 1, 1, 0, bias=False)
        self.norm = nn.GroupNorm(num_groups=4, num_channels=out_channels)

    def forward(self, x):
        x = self.dw_conv(x)
        x = self.pw_conv(x)
        x = self.norm(x)
        return x

class ResBlock(nn.Module):
    def __init__(self, module, act_layer=nn.PReLU()):
        super(ResBlock, self).__init__()
        self.module = module
        self.act = act_layer

    def forward(self, x):
        out = self.module(x)

        if out.shape == x.shape:
            out = out + x

        return self.act(out)


class LightDehaze_Net_Improved(nn.Module):
    def __init__(self):
        super(LightDehaze_Net_Improved, self).__init__()


        self.act = nn.PReLU()
        self.layer1 = BasicConvBlock(3, 8, 1, 1, 0)

        self.layer2 = ResBlock(BasicConvBlock(8, 8, 3, 1, 1), self.act)

        self.layer3 = ResBlock(LargeKernelConvBlock(8, 8, kernel_size=5), self.act)


        self.layer4 = ResBlock(LargeKernelConvBlock(16, 16, kernel_size=7), self.act)

        self.layer5 = ResBlock(BasicConvBlock(16, 16, 3, 1, 1), self.act)

        self.layer6 = ResBlock(BasicConvBlock(16, 16, 3, 1, 1), self.act)

        self.layer7 = ResBlock(BasicConvBlock(32, 32, 3, 1, 1), self.act)

        self.bottleneck = BasicConvBlock(56, 16, 1, 1, 0)

        self.layer8 = nn.Conv2d(16, 3, 3, 1, 1, bias=True)

        self.gap = nn.AdaptiveAvgPool2d(1)
        self.a_predictor = nn.Sequential(
            nn.Linear(56, 16),
            nn.PReLU(),
            nn.Linear(16, 3),
            nn.Sigmoid()
        )

    def forward(self, img):

        x1 = self.act(self.layer1(img))

        x2 = self.layer2(x1)
        x3 = self.layer3(x2)

        cat1 = torch.cat((x1, x3), 1)

        x4 = self.layer4(cat1)
        x5 = self.layer5(x4)
        x6 = self.layer6(x5)


        cat2 = torch.cat((x4, x6), 1)


        x7 = self.layer7(cat2)

        cat3 = torch.cat((x2, x5, x7), 1)


        features = self.act(self.bottleneck(cat3))
        K = self.layer8(features)


        global_feat = self.gap(cat3).view(cat3.size(0), -1)
        A = self.a_predictor(global_feat).view(-1, 3, 1, 1)

        term1 = K * img
        term2 = K * A
        clean_image = self.act(term1 - term2 + A)

        return clean_image


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)



