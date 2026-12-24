import torch

from vfmunsupreg.modules.loss.hardest_contrastive import contrastive_hardest_negative_loss

from .teacher import nearest


class RegistrationLoss:
    def __init__(self, config):
        self.config = config

    def __call__(self, source, target, pairs):
        pos, neg = contrastive_hardest_negative_loss(
            source, target, pairs,
            self.config["positive_margin"], self.config["negative_margin"],
            self.config["positive_samples"], self.config["negative_samples"],
        )
        return pos + neg

    def student(self, source, target, teacher_source, teacher_target, pairs, mat_weight, gram_weight):
        teacher_source = teacher_source.detach()
        teacher_target = teacher_target.detach()
        with torch.no_grad():
            _, forward = nearest(teacher_source, teacher_target)
            _, backward = nearest(teacher_target, teacher_source)
            a, b = pairs.unbind(dim=1)
            anchors = pairs[(forward[a] == b) & (backward[b] == a)]

        alignment = self(source, teacher_target, anchors) + self(teacher_source, target, anchors)
        gram = (_gram_error(source, teacher_source) + _gram_error(target, teacher_target)) / 2
        return self(source, target, pairs) + mat_weight * (alignment + gram_weight * gram)


def _gram_error(student, teacher):
    student_gram = (student.T @ student) / len(student)
    teacher_gram = (teacher.T @ teacher) / len(teacher)
    return (student_gram - teacher_gram).square().mean()
