"""Local gradients for the MNIST adaptation of FedKD."""

import torch.nn.functional as F


def mentor_mentee_losses(student, mentor, projection, images, labels):
    student_logits, student_hidden = student.forward_with_hidden(images)
    mentor_logits, mentor_hidden = mentor.forward_with_hidden(images)
    student_task = F.cross_entropy(student_logits, labels, reduction='none')
    mentor_task = F.cross_entropy(mentor_logits, labels, reduction='none')

    student_log_probs = student_logits.log_softmax(dim=1)
    mentor_log_probs = mentor_logits.log_softmax(dim=1)
    student_kl = F.kl_div(student_log_probs, mentor_log_probs.detach(),
                          log_target=True, reduction='none').sum(dim=1)
    mentor_kl = F.kl_div(mentor_log_probs, student_log_probs.detach(),
                         log_target=True, reduction='none').sum(dim=1)

    projected = projection(student_hidden)
    student_hint = (projected - mentor_hidden.detach()).square().mean(dim=1)
    mentor_hint = (mentor_hidden - projected.detach()).square().mean(dim=1)
    # Each loss differentiates only its own model and uses its peer as a target.
    student_weight = (student_task + mentor_task.detach()).clamp_min(1e-6).reciprocal()
    mentor_weight = (mentor_task + student_task.detach()).clamp_min(1e-6).reciprocal()
    student_loss = student_task + student_weight * (student_kl + student_hint)
    mentor_loss = mentor_task + mentor_weight * (mentor_kl + mentor_hint)
    return student_loss.mean(), mentor_loss.mean()


def client_gradients(student, images, labels, batch_size, order, *, mentor=None,
                     projection=None, local_optimizer=None):
    """Evaluate gradients at the shared student and take one private mentor step."""
    student.train()
    student.zero_grad(set_to_none=True)
    if local_optimizer is not None:
        mentor.train()
        local_optimizer.zero_grad(set_to_none=True)
    for indices in order.split(batch_size):
        batch_images, batch_labels = images[indices], labels[indices]
        if mentor is None:
            loss = F.cross_entropy(student(batch_images), batch_labels)
        else:
            student_loss, mentor_loss = mentor_mentee_losses(
                student, mentor, projection, batch_images, batch_labels,
            )
            loss = student_loss + mentor_loss
        (loss * (len(indices) / len(labels))).backward()
    if local_optimizer is not None:
        local_optimizer.step()
    return {name: parameter.grad.detach() for name, parameter in student.named_parameters()}
