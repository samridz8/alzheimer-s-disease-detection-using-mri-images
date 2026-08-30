function previewSelectedImage(input) {
    const preview = document.getElementById("image-preview");
    const filename = document.getElementById("selected-file");
    const file = input.files && input.files[0];

    if (!file) {
        preview?.classList.remove("is-visible");
        filename?.classList.remove("is-visible");
        return;
    }

    if (filename) {
        filename.textContent = `Selected file: ${file.name}`;
        filename.classList.add("is-visible");
    }

    if (preview && file.type.startsWith("image/")) {
        preview.src = URL.createObjectURL(file);
        preview.classList.add("is-visible");
    } else {
        preview?.classList.remove("is-visible");
    }
}
