# Spark cheatsheet

> **How to read this file**
>
> - Grey boxes that start with `>>>` are **commands for the terminal**.
>   Copy only the part **after** `>>>`. **Do not copy the `>>>` itself!** Then press Enter.
> - Placeholders like `name`, `my_folder` or `add_here` (written in *italics* in the text) must be replaced with your own user name, folder name, etc. – also inside the commands.

Follow every step carefully and make sure you're replacing everything in the right way. Not all of this is copy & paste: sometimes you need to adjust it to your own name, data, etc.

> ⚠️ **This won't work anymore next week**, but maybe you can set it up similarly when you have permanent access.

---

# 1. Preparing data

**1.** On your computer, make a folder where you collect all the necessary files:

- training data (e.g. `my-data-0`)
- the configuration script (e.g. `training_config.py` or `lora_config.py`)
- the training file (e.g. `diffusion_model_training.py` or `train_lora.py`)
- the image generation script (e.g. `generate_images.py` or `generate_lora.py`)
- models you want to use as a base to fine-tune from (in the diffusion model training)

**2.** Make sure all your files are correctly set up:

- In the configuration files, set the epochs, the `output_dir` (what your model should be called) and `resume_from` (if you want to continue training in the diffusion model case).
- In the training file, connect your dataset if necessary.
- Consult the `how_to.md` files in the `diffusion` or `stable-diffusion` folder for details.
- To check how much time it takes to train, it is a good idea to set the number of epochs to 2 or 3, then train for only these few epochs to do a timing check (more about this later).

---

# 2. Logging in & setting up Spark

Make sure you're logged into the ZHdK Wifi (otherwise this won't work).

Replace *name* below with your user name for Spark.
If the URL of the Spark is different in the future, also replace all the `spark-3f9c.byod...` with the new URL.

**1.** In your terminal, log into Spark:

```bash
>>> ssh -i ~/.ssh/spark_ed25519 name@spark-3f9c.byod.zhdk.ch
```

You should see `name@spark-3f9c` or something similar in bright green at the beginning of the line in your terminal.

**2.** If you're logging in for the **first time**, create a venv and install everything that is necessary. Check `venv.md` for more info. You'll need to run the `python -m venv venv` command first.

**3.** If you're logging in for the **second time**, start your venv. First check if you're in the folder that has the venv. In your terminal, type:

```bash
>>> ls
```

This lists all the files and folders in your current folder. If you see `venv` there, type:

```bash
>>> source venv/bin/activate
```

The line should now say `(venv) name@spark-3f9c`.

If you cannot find `venv` in the list that `ls` printed, move into one of the folders there. Replace *folder_name* with the folder you want to move into:

```bash
>>> cd folder_name
```

With the venv started, you are now ready to upload everything.

---

# 3. Upload to Spark

**1.** Open a new terminal tab with `cmd + t`. Make sure you're **not** logged into Spark there: the line in the terminal should show your name, but not mention Spark.

**2.** Check if the folder you would like to upload really contains everything you'll need.

**3.** Find the path of the folder you want to copy to the Spark (e.g. drag and drop it into your terminal). Copy the path here, so you can edit it more easily:

Path to folder to upload: ____________________

**4.** Delete everything before `Desktop` or `Documents` (this is not needed).

**5.** In the command below:

- replace *path/to/my_folder* with the path you copied above (starting with `Desktop` or `Documents`)
- replace *name* with your Spark user name, **in both places**: `name@spark...` and `/home/name/`

```bash
>>> rsync -avzh --progress -e "ssh -i ~/.ssh/spark_ed25519 -o IdentitiesOnly=yes" ~/path/to/my_folder name@spark-3f9c.byod.zhdk.ch:/home/name/
```

Press Enter. You should now see that it is uploading files.

**6.** Go to the terminal tab where you are logged into Spark (check for the green font and `(venv) name@spark...`). There, type:

```bash
>>> ls
```

Check if the folder you have just uploaded shows up in the list. If yes, perfect: your files are now on the Spark.

---

# 4. Start training

**1.** In the Spark terminal tab, move into the folder you just uploaded. Replace *my_folder* with your folder name:

```bash
>>> cd my_folder
```

**2.** Quickly check if all the files are there:

```bash
>>> ls
```

**3.** Start your training:

```bash
>>> python diffusion_model_training.py
```

or

```bash
>>> python train_lora.py
```

**4.** In the case of the diffusion model training: if you set a low number of epochs to check the timing, wait until they are done and check how long they took. At the very end of the white part of the progress line, there should be a time.

**5.** To update the number of epochs afterwards, type:

```bash
>>> nano training_config.py
```

This opens the training config file, so you can change the number of epochs. Move around with the arrow keys; the mouse won't work here.

To save and close the file: press `ctrl + x` (close), then `Y` (save), then Enter. You should be back in your terminal.

**6.** Start the training like before, then wait until the training is done.

---

# 5. Generating images

If your image generation script is on the Spark (e.g. `generate_images.py` or `generate_lora.py`), you can also generate images now. Follow the `how_to.md` files in the `diffusion` or `stable-diffusion` folder.

---

# 6. Downloading your model and images

**1.** In the Spark terminal tab, type:

```bash
>>> ls
```

It lists all the files in the folder you are currently in. Check which one is the latest model you created or, if you generated images, the folder with your generated images. A diffusion model folder contains other folders like `logs`, `samples` etc.

Copy the name of the latest model here:

Model name: ____________________

**2.** In the `rsync` command below:

- replace *add_here* (after `/home/name/`) with the path to the model on the Spark. It is inside the folder you uploaded (whatever you named it), then the name of your model, e.g. `my_folder/ddpm-my-data-0-64`.
- replace *name* with your user name, **in both places**.

> ⚠️ Make sure you only copy the model or the generated images. Otherwise you might also download your whole training set, or everything that was installed in the venv.

**3.** In a terminal window that is **not** logged into Spark (open a new one with `cmd + t`), paste:

```bash
>>> rsync -avzh --progress --partial -e "ssh -i ~/.ssh/spark_ed25519 -o IdentitiesOnly=yes" name@spark-3f9c.byod.zhdk.ch:/home/name/add_here ~/spark_done
```

Press Enter. This downloads the model to your computer, into a folder called `spark_done` in your home folder. In Finder, the home folder is in the left sidebar: the house icon, usually named like your user name on the computer.

**4.** Copy the downloaded folder to where you'd like to have it on your laptop, e.g. into your `diffusion` folder.

---

# 7. Generating images on your laptop

**1.** Make sure your terminal is in the folder where you just placed your model. It should say something like `(venv) username@computer-name diffusion`.

If it does not show the right folder, type `cd` and a space, drag and drop the correct folder into your terminal, and press Enter.

If it does not show `(venv)`: look for the folder that contains `venv`, move there with `cd`, run `source venv/bin/activate`, then go back to the folder where your model is.

**2.** Generate images. Replace *the_name_of_your_model* with the name of the folder you just downloaded:

```bash
>>> python generate_images.py --model the_name_of_your_model
```

**3.** To make more images, use `--num`:

```bash
>>> python generate_images.py --model the_name_of_your_model --num 32
```
