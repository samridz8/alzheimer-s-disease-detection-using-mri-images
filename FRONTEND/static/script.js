// Show selected image
function previewImage() {
    const file = document.getElementById("fileInput").files[0];
    const preview = document.getElementById("preview");

    if (file) {
        const reader = new FileReader();

        reader.onload = function (e) {
            preview.src = e.target.result;
        };

        reader.readAsDataURL(file);
    }
}

// Temporary fake prediction (since backend not connected yet)
function fakePredict() {
    const result = document.getElementById("result");

    const classes = [
        "NonDemented",
        "VeryMildDemented",
        "MildDemented",
        "ModerateDemented"
    ];

    const randomClass = classes[Math.floor(Math.random() * classes.length)];

    result.innerText = "🧠 Prediction: " + randomClass;
}