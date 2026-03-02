import 'dotenv/config';
import express from 'express';
import multer from 'multer';
import sharp from 'sharp';
import cors from 'cors';
import path from 'path';
import { fileURLToPath } from 'url';
import { GoogleGenAI, Type } from '@google/genai';
import { createServer as createViteServer } from 'vite';

// Prevent server crashes from unhandled errors
process.on('uncaughtException', (err) => {
    console.error('Uncaught Exception:', err);
});

process.on('unhandledRejection', (reason, promise) => {
    console.error('Unhandled Rejection at:', promise, 'reason:', reason);
});

// Disable sharp cache and limit concurrency to prevent OOM
sharp.cache(false);
sharp.concurrency(1);

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
const PORT = 3000;

app.use(cors());
app.use(express.json({ limit: '50mb' }));

// Configure multer for memory storage
const upload = multer({ 
    storage: multer.memoryStorage(),
    limits: { fileSize: 5 * 1024 * 1024 } // 5MB limit
});

// Helper to convert buffer to base64
function bufferToBase64(buffer: Buffer, mimeType: string) {
    return `data:${mimeType};base64,${buffer.toString('base64')}`;
}

// Simple background removal (thresholding) for white backgrounds
async function removeWhiteBackground(imageBuffer: Buffer): Promise<Buffer> {
    // Resize first to prevent OOM on large images
    const resizedBuffer = await sharp(imageBuffer)
        .resize({ width: 800, height: 800, fit: 'inside', withoutEnlargement: true })
        .toBuffer();

    const { data, info } = await sharp(resizedBuffer)
        .ensureAlpha()
        .raw()
        .toBuffer({ resolveWithObject: true });

    for (let i = 0; i < data.length; i += 4) {
        const r = data[i];
        const g = data[i + 1];
        const b = data[i + 2];
        // If pixel is close to white (threshold 240)
        if (r > 240 && g > 240 && b > 240) {
            data[i + 3] = 0; // Set alpha to 0 (transparent)
        }
    }

    // Smooth edges slightly and return as PNG
    return sharp(data, {
        raw: {
            width: info.width,
            height: info.height,
            channels: 4
        }
    })
    .blur(0.5) // Slight blur to smooth edges
    .png()
    .toBuffer();
}

// Complex background removal placeholder
async function removeComplexBackground(imageBuffer: Buffer): Promise<Buffer> {
    // In a real production scenario, you would call a Python microservice running Segment Anything (SAM)
    // or rembg. Here we simulate it by applying a vignette/mask or just returning the white background removal
    // to ensure the pipeline is stable and functional without external dependencies.
    return removeWhiteBackground(imageBuffer);
}

// API Endpoint for processing jewelry images
app.post('/api/process-jewelry', upload.single('image'), async (req, res) => {
    try {
        const startTime = Date.now();

        if (!req.file) {
            return res.status(400).json({ error: 'No image uploaded' });
        }

        const imageBuffer = req.file.buffer;
        const metadataStr = req.body.metadata;
        
        if (!metadataStr) {
            return res.status(400).json({ error: 'No metadata provided' });
        }

        const metadata = JSON.parse(metadataStr);

        if (metadata.detected_type === 'None') {
            return res.status(400).json({ error: 'No jewelry detected in the image.' });
        }

        // 2. Process Image based on metadata
        let processedBuffer: Buffer;
        let modelUsed = '';

        if (metadata.person_detected || metadata.background_type === 'complex') {
            // Use complex background removal
            processedBuffer = await removeComplexBackground(imageBuffer);
            modelUsed = 'Simulated Segmentation (Fallback to Sharp)';
        } else {
            // Plain white background
            processedBuffer = await removeWhiteBackground(imageBuffer);
            modelUsed = 'Sharp Thresholding';
        }

        // 3. Handle Quantity (Mirror single earring)
        if (metadata.detected_type === 'Earring' && metadata.quantity === 'single') {
            const original = sharp(processedBuffer);
            const metadata_img = await original.metadata();
            
            const mirrored = await sharp(processedBuffer).flop().toBuffer();
            
            // Combine them side-by-side
            processedBuffer = await sharp({
                create: {
                    width: (metadata_img.width || 0) * 2 + 20,
                    height: metadata_img.height || 0,
                    channels: 4,
                    background: { r: 0, g: 0, b: 0, alpha: 0 }
                }
            })
            .composite([
                { input: processedBuffer, left: 0, top: 0 },
                { input: mirrored, left: (metadata_img.width || 0) + 20, top: 0 }
            ])
            .png()
            .toBuffer();
            
            metadata.quantity = 'pair (auto-mirrored)';
        }

        // 4. Optimize resolution for web
        processedBuffer = await sharp(processedBuffer)
            .resize({ width: 800, height: 800, fit: 'inside', withoutEnlargement: true })
            .png({ quality: 80, compressionLevel: 9 })
            .toBuffer();

        const processingTimeMs = Date.now() - startTime;

        // 5. Return response
        res.json({
            metadata: {
                detected_type: metadata.detected_type,
                quantity: metadata.quantity,
                background_type: metadata.background_type,
                person_detected: metadata.person_detected,
                model_used: modelUsed,
                processing_time_ms: processingTimeMs
            },
            processed_image: bufferToBase64(processedBuffer, 'image/png')
        });

    } catch (error: any) {
        console.error('Processing error:', error);
        res.status(500).json({ error: 'Internal server error during processing', details: error.message });
    }
});

// Vite middleware for development
async function startServer() {
    // API error handler to ensure JSON responses instead of Vite's HTML error overlay
    app.use('/api', (err: any, req: express.Request, res: express.Response, next: express.NextFunction) => {
        console.error('API error handler:', err);
        res.status(err.status || 500).json({ 
            error: err.message || 'Internal Server Error',
            details: err.toString()
        });
    });

    if (process.env.NODE_ENV !== 'production') {
        const vite = await createViteServer({
            server: { middlewareMode: true },
            appType: 'spa',
        });
        app.use(vite.middlewares);
    } else {
        app.use(express.static(path.join(__dirname, 'dist')));
    }

    // Global error handler
    app.use((err: any, req: express.Request, res: express.Response, next: express.NextFunction) => {
        console.error('Global error handler:', err);
        res.status(err.status || 500).json({ 
            error: err.message || 'Internal Server Error',
            details: err.toString()
        });
    });

    app.listen(PORT, '0.0.0.0', () => {
        console.log(`Server running on http://localhost:${PORT}`);
    });
}

startServer();
