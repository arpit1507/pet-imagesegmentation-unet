import { CONFIG } from "./config.js";

import {
    checkHealth,
    getModelInfo,
    predictImage
} from "./api.js";


// Access HTML elements

const getElement = (id) => document.getElementById(id);

const uploadButton = getElement("upload-button");
const imageInput = getElement("image-input");
const dropZone = getElement("drop-zone");

const workspace = getElement("workspace");

const originalImage = getElement("original-image");
const resultImage = getElement("result-image");

const imageSize = getElement("image-size");

const threshold = getElement("threshold");
const thresholdValue = getElement("threshold-value");

const outputType = getElement("output-type");

const predictButton = getElement("predict-button");
const resetButton = getElement("reset-button");
const downloadButton = getElement("download-button");

const placeholder = getElement("placeholder");

const inferenceTime = getElement("inference-time");

const statusDot = getElement("status-dot");
const statusText = getElement("status-text");

const errorMessage = getElement("error-message");


// Application state

let selectedFile = null;

let originalURL = null;

let resultURL = null;

let modelConfig = null;

let isProcessing = false;


// Initialize application

async function initializeApp() {

    try {

        const health = await checkHealth();

        if (health.status !== "ready") {
            throw new Error("Model unavailable.");
        }

        modelConfig = await getModelInfo();

        threshold.value = modelConfig.threshold;

        thresholdValue.textContent =
            modelConfig.threshold.toFixed(2);

        statusText.textContent = "API Online";

        statusDot.className = "status-dot online";

        predictButton.disabled =
            !selectedFile || isProcessing;

    } catch (error) {

        statusText.textContent = "API Offline";

        statusDot.className = "status-dot offline";

        errorMessage.textContent =
            "Unable to connect to the API. Start the backend and refresh.";

        console.error(error);
    }
}


// Clear previous prediction

function clearResult() {

    if (resultURL) {

        URL.revokeObjectURL(resultURL);

        resultURL = null;
    }

    resultImage.removeAttribute("src");

    resultImage.hidden = true;

    placeholder.hidden = false;

    placeholder.textContent =
        "Your result will appear here.";

    downloadButton.hidden = true;

    downloadButton.removeAttribute("href");

    inferenceTime.textContent = "";
}


// Image selection

uploadButton.addEventListener("click", () => {

    imageInput.click();
});


imageInput.addEventListener("change", (event) => {

    const file = event.target.files[0];

    if (file) {
        handleImage(file);
    }
});


// Image validation and preview

function handleImage(file) {

    if (!CONFIG.ALLOWED_FILE_TYPES.includes(file.type)) {

        errorMessage.textContent =
            "Please upload a JPEG, PNG or WebP image.";

        return;
    }

    if (file.size > CONFIG.MAX_FILE_SIZE) {

        errorMessage.textContent =
            "Image size must be below 10 MiB.";

        return;
    }

    clearResult();

    selectedFile = null;

    predictButton.disabled = true;

    if (originalURL) {
        URL.revokeObjectURL(originalURL);
    }

    originalURL = URL.createObjectURL(file);

    originalImage.onload = () => {

        const width = originalImage.naturalWidth;

        const height = originalImage.naturalHeight;

        if (width * height > 16000000) {

            errorMessage.textContent =
                "Please choose an image below 16 megapixels.";

            return;
        }

        selectedFile = file;

        imageSize.textContent =
            `${width} × ${height}`;

        dropZone.hidden = true;

        workspace.hidden = false;

        predictButton.disabled = !modelConfig;

        if (modelConfig) {
            errorMessage.textContent = "";
        }
    };

    originalImage.onerror = () => {

        errorMessage.textContent =
            "Unable to open the selected image.";

        selectedFile = null;
    };

    originalImage.src = originalURL;
}


// Drag and drop

dropZone.addEventListener("dragover", (event) => {

    event.preventDefault();

    dropZone.classList.add("drag-active");
});


dropZone.addEventListener("dragleave", () => {

    dropZone.classList.remove("drag-active");
});


dropZone.addEventListener("drop", (event) => {

    event.preventDefault();

    dropZone.classList.remove("drag-active");

    const file = event.dataTransfer.files[0];

    if (file) {
        handleImage(file);
    }
});


// Threshold adjustment

threshold.addEventListener("input", () => {

    thresholdValue.textContent =
        Number(threshold.value).toFixed(2);

    clearResult();
});


outputType.addEventListener("change", clearResult);


// Perform prediction

predictButton.addEventListener("click", async () => {

    if (!selectedFile || isProcessing) {
        return;
    }

    try {

        isProcessing = true;

        clearResult();

        predictButton.disabled = true;

        resetButton.disabled = true;

        outputType.disabled = true;

        threshold.disabled = true;

        predictButton.textContent = "Processing...";

        errorMessage.textContent = "";

        placeholder.textContent =
            "Generating segmentation...";


        const startTime = performance.now();


        const result = await predictImage(

            selectedFile,

            Number(threshold.value),

            outputType.value

        );


        const totalTime = performance.now() - startTime;


        resultURL = URL.createObjectURL(
            result.image
        );

        resultImage.src = resultURL;

        resultImage.hidden = false;

        placeholder.hidden = true;


        inferenceTime.textContent =
            result.inferenceTime !== null
                ? `${result.inferenceTime} ms inference`
                : "Completed";


        downloadButton.href = resultURL;

        downloadButton.download =
            `petcut_${outputType.value}.png`;

        downloadButton.hidden = false;


        console.log(
            "Request duration:",
            totalTime.toFixed(2),
            "ms"
        );

    } catch (error) {

        errorMessage.textContent = error.message;

        placeholder.textContent =
            "Prediction failed. Please try again.";

        console.error(error);

    } finally {

        isProcessing = false;

        predictButton.disabled = false;

        resetButton.disabled = false;

        outputType.disabled = false;

        threshold.disabled = false;

        predictButton.textContent = "Generate Result";
    }
});


// Reset application

resetButton.addEventListener("click", () => {

    selectedFile = null;

    imageInput.value = "";

    originalImage.removeAttribute("src");

    if (originalURL) {

        URL.revokeObjectURL(originalURL);

        originalURL = null;
    }

    clearResult();

    workspace.hidden = true;

    dropZone.hidden = false;

    errorMessage.textContent = "";

    predictButton.disabled = true;

    threshold.value =
        modelConfig?.threshold ?? 0.45;

    thresholdValue.textContent =
        Number(threshold.value).toFixed(2);

    outputType.value = "remove_background";

});


// Start application

initializeApp();