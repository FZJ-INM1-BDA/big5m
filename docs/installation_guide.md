# BIG5M – Getting Started and installation guide

## 1. Overview

BIG5M relates group-average in vivo imaging maps from MRI and PET (the
pentamodal, or 5M, maps) to cortical histology from BigBrain. It compares the
two modalities area by area across the Julich-Brain atlas and tests the
relationship against a spatial null model. BIG5M runs as a plugin of the
napari image viewer on your own computer; no programming is required.

**Note on the area categories.** BIG5M can colour and filter the areas by
cortex type and by Yeo network. Both assignments are drafts that are still
being reviewed by anatomists; they are marked "(draft)" in the program. Do not
report results that depend on them as final.

**What you need**

- A computer with Windows 10/11 (64-bit), macOS on Apple Silicon (M1 or
  later), or Linux (64-bit).
- About 1 GB of free disk space for the program, plus space for the maps you
  download.
- An internet connection for the installation and for downloading maps.
- An EBRAINS account. The maps are stored on EBRAINS; without an account the
  program starts, but no maps can be loaded.

## 2. Before you start

1. **Create an EBRAINS account**, if you do not have one yet:
   <https://ebrains.eu/register>
2. **Request access to the 5M maps.** Until the maps are published, access
   needs to be enabled for your EBRAINS account. Write to
   <t.dickscheid@fz-juelich.de> and give your EBRAINS user name.

## 3. Installation

### 3.1 Windows

1. Download the installer for Windows,
   `BIG5M-0.1.0-Windows-x86_64.exe`, from the
   [download page](https://github.com/FZJ-INM1-BDA/big5m/releases/latest).
2. Double-click the downloaded file.
3. Windows may show the message **"Windows protected your PC"**. This
   appears because the installer is not yet signed with a certificate. Click
   **More info**, then **Run anyway**.
4. Follow the installation assistant. The program is installed for your user
   account only; administrator rights are not needed.

When the installation has finished, you find **BIG5M** in the Start menu
and on the desktop. The program itself is installed in
`%LOCALAPPDATA%\BIG5M`.

### 3.2 macOS

1. Download the installer for macOS, `BIG5M-0.1.0-macOS-arm64.pkg`, from
   the [download page](https://github.com/FZJ-INM1-BDA/big5m/releases/latest). It is for Macs with Apple silicon (M1 or
   newer).
2. Double-click the downloaded file. macOS will refuse to open it with a
   message that it cannot verify the developer. This appears because the
   installer is not yet signed by Apple. Click **Done** (not "Move to Bin").
3. Open **System Settings → Privacy & Security**. Scroll down to the message
   about the blocked installer and click **Open Anyway**. Confirm with your
   password or Touch ID.
4. Follow the installation assistant.

When the installation has finished, you find **BIG5M** in the Launchpad
and in the folder **Applications** in your home folder. The program itself
is installed in `~/Library/BIG5M`.

### 3.3 Linux

On Linux, BIG5M is installed with **uv**, a tool that installs Python
programs together with everything they need. Open a terminal and run the
following commands one after the other.

1. Install uv (skip this step if uv is already installed):

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

   Then close the terminal and open a new one, so that the `uv` command is
   found.

2. Install BIG5M:

   ```bash
   uv tool install --python 3.11 "big5-napari[siibra] @ git+https://github.com/FZJ-INM1-BDA/big5m@v0.1.0"
   ```

   uv downloads a suitable Python version by itself; you do not need to
   install Python first.

3. Start BIG5M:

   ```bash
   big5-napari
   ```

If the command `big5-napari` is not found, run `uv tool update-shell`, then
open a new terminal and try again.

If the program stops with an error mentioning **Qt** or **xcb**, some system
libraries for the graphical interface are missing. On Ubuntu or Debian,
install them with:

```bash
sudo apt install libgl1 libegl1 libxkbcommon-x11-0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-randr0 libxcb-render-util0 libxcb-shape0 libxcb-xinerama0 libxcb-xfixes0
```

On other distributions, install the corresponding packages with their
package manager.

## 4. First start

1. **Start BIG5M** from the Start menu (Windows), the Launchpad (macOS) or
   with `big5-napari` in a terminal (Linux). The first start can take up to a
   minute.
2. The napari viewer opens with the BIG5M panel on the right-hand side.
   Because no maps have been downloaded yet, BIG5M asks whether to retrieve
   them now.
3. **Sign in to EBRAINS.** Click **Retrieve maps**. Your web browser opens
   the EBRAINS login page. Log in and confirm the request. If no browser
   opens, the panel shows a link that you can copy into your browser.
   (If you clicked **Later**, click **Retrieve maps** at the top of the panel
   whenever you are ready.)
4. Back in BIG5M, the lists of histological and 5M maps fill up, and the
   default maps (BigBrain staining and the T1w/T2w ratio) are loaded.

The first time a map is loaded, it is downloaded from EBRAINS, which can take
a moment. Downloaded maps are kept on your computer, so later starts are
fast and work without signing in again. To check for new maps, click the
**cloud icon** at the top right of the panel; this asks you to sign in
again.

## 5. Using your own NIfTI files

Besides the BigBrain and 5M maps from EBRAINS, BIG5M analyses any volume you
have as a NIfTI file (`.nii` or `.nii.gz`), for example your own group map.

- **As one of the two maps:** open the list of histological maps or the list
  of 5M maps and choose **Load from file...** at its end. Your file then
  takes that map's place in all views and analyses.
- **As a region of interest:** in the tab **Within region of interest**,
  choose **File** as the source and select a mask file.

The files must be in **ICBM 2009c** space, the space of the BIG5M maps;
BIG5M does not register images. No EBRAINS account is needed for your own
files.

## 6. Updating and uninstalling

**Updating**

- **Windows and macOS:** download the installer of the new version from this
  page and install it as described in Section 3.
- **Linux:** run the command below, with `v0.1.0` replaced by the new
  version shown on the [download page](https://github.com/FZJ-INM1-BDA/big5m/releases/latest):

  ```bash
  uv tool install --force --python 3.11 "big5-napari[siibra] @ git+https://github.com/FZJ-INM1-BDA/big5m@v0.1.0"
  ```

**Uninstalling**

- **Windows:** open **Settings → Apps → Installed apps**, find **BIG5M**,
  and choose **Uninstall**.
- **macOS:** delete the folder `~/Library/BIG5M` and the app **BIG5M** in
  the folder **Applications** in your home folder.
- **Linux:** run

  ```bash
  uv tool uninstall big5-napari
  ```

**Removing downloaded maps.** Downloaded maps are not removed with the
program. They are kept in the folder `.cache/big5-napari` in your home
folder (on Windows: `C:\Users\<your user name>\.cache\big5-napari`). Delete
this folder to free the space.

## 7. Troubleshooting

**The lists of maps stay empty.**
You are not signed in, or your login has expired. Click **Retrieve maps** or
the cloud icon at the top right of the panel and sign in again. If the lists stay empty after signing in,
your EBRAINS account may not yet have access to the maps (see Section 2).

**No browser opens when signing in.**
Copy the link shown in the panel into your web browser and log in there.

**Signing in fails, or the maps cannot be read after signing in.**
Run the sign-in check: on Windows, start **BIG5M - Check EBRAINS sign-in**
from the Start menu; on macOS and Linux, run `big5-napari --check-login` in a
terminal (on macOS: `~/Library/BIG5M/bin/big5-napari --check-login`). It
goes through the sign-in step by step and names the step that fails. Send
its output along with your question.

**Windows or macOS refuses to run the installer.**
See the steps for the security warning in Section 3.1 (Windows) or 3.2
(macOS).

**Linux: the program does not start and reports an error about Qt or xcb.**
Install the system libraries listed in Section 3.3.

**A map looks outdated after it was updated on EBRAINS.**
Delete the folder with the downloaded maps (Section 6) and load the map
again.

## 8. Help and contact

- Questions, problems and access to the maps: <t.dickscheid@fz-juelich.de>
- Bug reports and source code:
  <https://github.com/FZJ-INM1-BDA/big5m>
- BIG5M is open-source software under the Apache 2.0 licence.
