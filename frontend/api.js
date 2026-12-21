import { CONFIG } from "./config.js";


async function request(endpoint, options = {}) {

    const controller = new AbortController();

    const timeout = setTimeout(
        () => controller.abort(),
        CONFIG.REQUEST_TIMEOUT
    );

    try {

        const response = await fetch(

            `${CONFIG.API_BASE_URL}${endpoint}`,

            {
                ...options,
                signal: controller.signal
            }
        );

        if (!response.ok) {

            const error = await response.json()
                .catch(() => ({}));

            const message =
                typeof error.detail === "string"
                    ? error.detail
                    : `Request failed with status ${response.status}`;

            throw new Error(message);
        }

        return response;

    } catch (error) {

        if (error.name === "AbortError") {

            throw new Error(
                "The server took too long to respond."
            );
        }

        throw error;

    } finally {

        clearTimeout(timeout);

    }
}


// Check backend availability

export async function checkHealth() {

    const response = await request("/health");

    return response.json();
}


// Retrieve model configuration

export async function getModelInfo() {

    const response = await request(
        "/api/v1/model/info"
    );

    return response.json();
}


// Request segmentation prediction

export async function predictImage(
    file,
    threshold,
    outputType
) {

    const formData = new FormData();

    formData.append("file", file);

    formData.append(
        "threshold",
        threshold.toString()
    );

    formData.append(
        "output_type",
        outputType
    );

    const response = await request(
        "/api/v1/predict",
        {
            method: "POST",
            body: formData
        }
    );

    const imageBlob = await response.blob();

    return {

        image: imageBlob,

        inferenceTime: response.headers.get(
            "X-Inference-Ms"
        ),

        threshold: response.headers.get(
            "X-Threshold"
        )

    };

}