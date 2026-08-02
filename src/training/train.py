import torch



def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    device
):


    model.train()


    total_loss = 0

    sex_loss_total = 0

    bone_age_loss_total = 0



    for images, sex, bone_age in loader:


        images = images.to(device)

        sex = sex.to(device)

        bone_age = bone_age.to(device)



        optimizer.zero_grad()



        # Forward

        sex_pred, bone_age_pred = model(images)



        # Loss

        loss, losses = criterion(
            sex_pred,
            bone_age_pred,
            sex,
            bone_age
        )



        # Backpropagation

        loss.backward()


        optimizer.step()



        total_loss += loss.item()


        sex_loss_total += losses["sex_loss"]

        bone_age_loss_total += losses["bone_age_loss"]



    num_batches = len(loader)



    results = {

        "total_loss": total_loss / num_batches,

        "sex_loss": sex_loss_total / num_batches,

        "bone_age_loss": bone_age_loss_total / num_batches

    }



    return results