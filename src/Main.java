import javax.swing.*;
import javax.swing.border.EmptyBorder;
import java.awt.*;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.text.DecimalFormat;
import java.util.*;
import java.util.List;

import weka.classifiers.Evaluation;
import weka.classifiers.trees.RandomForest;
import weka.core.Instance;
import weka.core.Instances;
import weka.core.converters.CSVLoader;
import weka.filters.Filter;
import weka.filters.unsupervised.attribute.NumericToNominal;

public class Main extends JFrame {
    private JLabel datasetStatus, transactionCount, modelStatus;
    private JTextArea resultArea;
    private File selectedDataset;
    private RandomForest model;
    private Instances testingData;
    private List<String> performanceLines = new ArrayList<>();
    private List<String> analysisLines = new ArrayList<>();
    private List<String> confusionLines = new ArrayList<>();
    private List<String> datasetLines = new ArrayList<>();
    private List<String[]> fraudRows = new ArrayList<>();
    private int tp, fp, tn, fn;
    private boolean detectionComplete = false;

    private final Color navy = new Color(7, 15, 30);
    private final Color blue = new Color(38, 145, 255);
    private final Color background = new Color(9, 18, 34);
    private final Color panelColor = new Color(16, 30, 51);
    private final Color textColor = new Color(235, 243, 255);
    private final Color mutedColor = new Color(148, 166, 190);

    public Main() {
        setTitle("Intelligent Credit Card Fraud Detection System");
        setSize(1100, 740);
        setMinimumSize(new Dimension(900, 650));
        setDefaultCloseOperation(JFrame.EXIT_ON_CLOSE);
        setLocationRelativeTo(null);

        JPanel main = new JPanel(new BorderLayout(16, 16));
        main.setBackground(background);
        main.setBorder(new EmptyBorder(20, 22, 20, 22));

        JPanel header = new JPanel();
        header.setLayout(new BoxLayout(header, BoxLayout.Y_AXIS));
        header.setBackground(navy);
        header.setBorder(new EmptyBorder(22, 25, 22, 25));
        JLabel title = new JLabel("CREDIT CARD FRAUD DETECTION");
        title.setFont(new Font("Segoe UI", Font.BOLD, 26));
        title.setForeground(Color.WHITE);
        JLabel subtitle = new JLabel("Intelligent Transaction Monitoring | Random Forest Algorithm");
        subtitle.setFont(new Font("Segoe UI", Font.PLAIN, 13));
        subtitle.setForeground(new Color(120, 190, 255));
        header.add(title);
        header.add(Box.createVerticalStrut(7));
        header.add(subtitle);

        JPanel actions = new JPanel(new FlowLayout(FlowLayout.LEFT, 10, 8));
        actions.setBackground(background);
        JButton upload = button("Upload Dataset", blue);
        JButton train = button("Train Model", new Color(5, 150, 105));
        JButton detect = button("Detect Fraud", new Color(220, 38, 38));
        JButton reports = button("Generate All Reports", new Color(124, 58, 237));
        JButton analysis = button("Analysis", new Color(37, 99, 235));
        actions.add(upload);
        actions.add(train);
        actions.add(detect);
        actions.add(reports);
        actions.add(analysis);

        JPanel cards = new JPanel(new GridLayout(1, 3, 12, 0));
        cards.setBackground(background);
        datasetStatus = new JLabel("Not Uploaded");
        transactionCount = new JLabel("0");
        modelStatus = new JLabel("Not Trained");
        cards.add(card("DATASET STATUS", datasetStatus));
        cards.add(card("TOTAL TRANSACTIONS", transactionCount));
        cards.add(card("MODEL STATUS", modelStatus));

        JPanel top = new JPanel(new BorderLayout(10, 10));
        top.setBackground(background);
        top.add(header, BorderLayout.NORTH);
        top.add(actions, BorderLayout.CENTER);
        top.add(cards, BorderLayout.SOUTH);

        JPanel outputCard = new JPanel(new BorderLayout(8, 10));
        outputCard.setBackground(panelColor);
        outputCard.setBorder(BorderFactory.createCompoundBorder(
                BorderFactory.createLineBorder(new Color(35, 65, 100)),
                new EmptyBorder(16, 18, 16, 18)));
        JLabel outputTitle = new JLabel("SYSTEM OUTPUT & REPORT SUMMARY");
        outputTitle.setFont(new Font("Segoe UI", Font.BOLD, 16));
        outputTitle.setForeground(textColor);
        resultArea = new JTextArea();
        resultArea.setEditable(false);
        resultArea.setLineWrap(true);
        resultArea.setWrapStyleWord(true);
        resultArea.setFont(new Font("Consolas", Font.PLAIN, 13));
        resultArea.setForeground(new Color(190, 215, 245));
        resultArea.setBackground(new Color(10, 22, 40));
        resultArea.setCaretColor(Color.WHITE);
        resultArea.setMargin(new Insets(14, 14, 14, 14));
        resultArea.setText("WELCOME TO CREDIT CARD FRAUD DETECTION SYSTEM\n\n"
                + "1. Upload the credit card CSV dataset.\n"
                + "2. Train the Random Forest model.\n"
                + "3. Detect fraudulent transactions.\n"
                + "4. Generate five PDF reports and a fraud-details CSV file.\n\n"
                + "System Status: Waiting for dataset...");
        outputCard.add(outputTitle, BorderLayout.NORTH);
        outputCard.add(new JScrollPane(resultArea), BorderLayout.CENTER);

        main.add(top, BorderLayout.NORTH);
        main.add(outputCard, BorderLayout.CENTER);
        setContentPane(main);

        upload.addActionListener(e -> uploadDataset());
        train.addActionListener(e -> trainModel());
        detect.addActionListener(e -> detectFraud());
        reports.addActionListener(e -> generateReports());
        analysis.addActionListener(e -> openAnalysis());
    }

    private JButton button(String text, Color color) {
        JButton b = new JButton(text);
        b.setFont(new Font("Segoe UI", Font.BOLD, 13));
        b.setForeground(Color.WHITE);
        b.setBackground(color);
        b.setFocusPainted(false);
        b.setBorder(BorderFactory.createCompoundBorder(
                BorderFactory.createLineBorder(color.darker()),
                new EmptyBorder(10, 15, 10, 15)));
        b.setOpaque(true);
        b.setCursor(new Cursor(Cursor.HAND_CURSOR));
        b.setPreferredSize(new Dimension(text.length() > 15 ? 205 : 165, 43));
        return b;
    }

    private JPanel card(String heading, JLabel value) {
        JPanel p = new JPanel(new BorderLayout(5, 10));
        p.setBackground(panelColor);
        p.setBorder(BorderFactory.createCompoundBorder(
                BorderFactory.createLineBorder(new Color(35, 65, 100)),
                new EmptyBorder(16, 18, 16, 18)));
        JLabel h = new JLabel(heading);
        h.setForeground(mutedColor);
        h.setFont(new Font("Segoe UI", Font.BOLD, 11));
        value.setFont(new Font("Segoe UI", Font.BOLD, 19));
        value.setForeground(blue);
        p.add(h, BorderLayout.NORTH);
        p.add(value, BorderLayout.CENTER);
        return p;
    }

    private void openAnalysis() {
        if (selectedDataset == null) {
            JOptionPane.showMessageDialog(this,
                    "Please upload the dataset first.",
                    "Dataset Required", JOptionPane.INFORMATION_MESSAGE);
            return;
        }
        new AnalysisDashboard(selectedDataset, model, testingData,
                tp, fp, tn, fn).setVisible(true);
    }

    private void uploadDataset() {
        JFileChooser chooser = new JFileChooser();
        chooser.setDialogTitle("Select Credit Card CSV Dataset");
        if (chooser.showOpenDialog(this) != JFileChooser.APPROVE_OPTION) return;
        File file = chooser.getSelectedFile();
        if (!file.getName().toLowerCase(Locale.ROOT).endsWith(".csv")) {
            JOptionPane.showMessageDialog(this, "Please select a CSV file.");
            return;
        }
        try (BufferedReader br = new BufferedReader(new FileReader(file))) {
            String header = br.readLine();
            if (header == null) throw new IOException("The selected CSV file is empty.");
            int rows = 0;
            while (br.readLine() != null) rows++;
            selectedDataset = file;
            model = null;
            testingData = null;
            detectionComplete = false;
            fraudRows.clear();
            performanceLines.clear();
            analysisLines.clear();
            confusionLines.clear();
            datasetLines.clear();
            datasetStatus.setText(file.getName());
            transactionCount.setText(String.format("%,d", rows));
            modelStatus.setText("Not Trained");
            resultArea.setText("DATASET UPLOADED SUCCESSFULLY\n\nFile: " + file.getName()
                    + "\nTransactions: " + rows + "\n\nClick Train Model to begin.");
        } catch (Exception ex) {
            JOptionPane.showMessageDialog(this, "Dataset error: " + ex.getMessage());
        }
    }

    private void trainModel() {
        if (selectedDataset == null) {
            JOptionPane.showMessageDialog(this, "Please upload the dataset first.");
            return;
        }
        model = null;
        testingData = null;
        detectionComplete = false;
        modelStatus.setText("Training...");
        resultArea.setText("Loading dataset...\nChecking missing values...\nPreprocessing...\nTraining Random Forest...\n\nPlease wait.");
        setCursor(Cursor.getPredefinedCursor(Cursor.WAIT_CURSOR));

        new SwingWorker<String, Void>() {
            private List<String> newDatasetLines;
            private List<String> newPerformanceLines;
            private List<String> newAnalysisLines;
            private List<String> newConfusionLines;
            private RandomForest trainedModel;
            private Instances testSet;

            @Override protected String doInBackground() throws Exception {
                CSVLoader loader = new CSVLoader();
                loader.setSource(selectedDataset);
                Instances data = loader.getDataSet();
                if (data.numAttributes() < 2) throw new Exception("Dataset must contain features and a class column.");
                int classIndex = data.numAttributes() - 1;
                data.setClassIndex(classIndex);

                int missing = 0;
                for (int r = 0; r < data.numInstances(); r++)
                    for (int c = 0; c < data.numAttributes(); c++)
                        if (data.instance(r).isMissing(c)) missing++;

                NumericToNominal filter = new NumericToNominal();
                filter.setAttributeIndices("last");
                filter.setInputFormat(data);
                data = Filter.useFilter(data, filter);
                data.setClassIndex(data.numAttributes() - 1);
                if (data.classAttribute().indexOfValue("0") < 0 || data.classAttribute().indexOfValue("1") < 0)
                    throw new Exception("Expected class labels 0 (genuine) and 1 (fraud) in the last CSV column.");

                data.randomize(new Random(42));
                data.stratify(5);
                Instances train = data.trainCV(5, 0);
                testSet = data.testCV(5, 0);
                int originalTrainCount = train.numInstances();
                if (train.numInstances() > 20000) {
                    train.randomize(new Random(42));
                    train = new Instances(train, 0, 20000);
                }
                trainedModel = new RandomForest();
                trainedModel.setNumIterations(10);
                trainedModel.setSeed(42);
                trainedModel.buildClassifier(train);

                Evaluation eval = new Evaluation(train);
                eval.evaluateModel(trainedModel, testSet);
                int fraudClass = testSet.classAttribute().indexOfValue("1");
                double[][] cm = eval.confusionMatrix();
                int aTN = (int) cm[0][0], aFP = (int) cm[0][1];
                int aFN = (int) cm[1][0], aTP = (int) cm[1][1];
                double precision = eval.precision(fraudClass);
                double recall = eval.recall(fraudClass);
                double f1 = eval.fMeasure(fraudClass);

                newDatasetLines = new ArrayList<>();
                newDatasetLines.add("Dataset file: " + selectedDataset.getName());
                newDatasetLines.add("Total records: " + data.numInstances());
                newDatasetLines.add("Total columns: " + data.numAttributes());
                newDatasetLines.add("Missing values: " + missing);
                newDatasetLines.add("Class column: " + data.classAttribute().name());
                newDatasetLines.add("Genuine records (class 0): " + countClass(data, "0"));
                newDatasetLines.add("Fraud records (class 1): " + countClass(data, "1"));
                newDatasetLines.add("Note: Missing-value count is measured before model preprocessing.");

                newPerformanceLines = new ArrayList<>();
                newPerformanceLines.add("Algorithm: Random Forest");
                newPerformanceLines.add("Trees: 10");
                newPerformanceLines.add("Training records used: " + train.numInstances());
                newPerformanceLines.add("Available training records before cap: " + originalTrainCount);
                newPerformanceLines.add("Testing records: " + testSet.numInstances());
                newPerformanceLines.add(String.format(Locale.US, "Accuracy: %.2f%%", eval.pctCorrect()));
                newPerformanceLines.add(String.format(Locale.US, "Precision (fraud class): %.2f%%", precision * 100));
                newPerformanceLines.add(String.format(Locale.US, "Recall (fraud class): %.2f%%", recall * 100));
                newPerformanceLines.add(String.format(Locale.US, "F1-score (fraud class): %.2f%%", f1 * 100));
                newPerformanceLines.add("Evaluation method: 5-fold stratified split; fold 1 used as test set.");

                newConfusionLines = new ArrayList<>();
                newConfusionLines.add("Actual genuine / predicted genuine (TN): " + aTN);
                newConfusionLines.add("Actual genuine / predicted fraud (FP): " + aFP);
                newConfusionLines.add("Actual fraud / predicted genuine (FN): " + aFN);
                newConfusionLines.add("Actual fraud / predicted fraud (TP): " + aTP);
                newConfusionLines.add("");
                newConfusionLines.add("TN = correctly identified genuine transaction.");
                newConfusionLines.add("FP = genuine transaction incorrectly flagged as fraud.");
                newConfusionLines.add("FN = fraudulent transaction missed by the model.");
                newConfusionLines.add("TP = fraudulent transaction correctly detected.");

                newAnalysisLines = new ArrayList<>();
                newAnalysisLines.add("Dataset total records: " + data.numInstances());
                newAnalysisLines.add("Genuine records in complete dataset: " + countClass(data, "0"));
                newAnalysisLines.add("Fraud records in complete dataset: " + countClass(data, "1"));
                newAnalysisLines.add("Test-set genuine records: " + (aTN + aFP));
                newAnalysisLines.add("Test-set fraud records: " + (aTP + aFN));
                newAnalysisLines.add("Test-set predicted genuine: " + (aTN + aFN));
                newAnalysisLines.add("Test-set predicted fraud: " + (aTP + aFP));
                newAnalysisLines.add(String.format(Locale.US, "Fraud share of complete dataset: %.4f%%", 100.0 * countClass(data, "1") / data.numInstances()));
                newAnalysisLines.add("The dataset is imbalanced: genuine transactions greatly outnumber fraud transactions.");
                newAnalysisLines.add("Test-set class distribution (genuine): " + bar(aTN + aFP, testSet.numInstances()));
                newAnalysisLines.add("Test-set class distribution (fraud): " + bar(aTP + aFN, testSet.numInstances()));

                return "MODEL TRAINED SUCCESSFULLY\n\n" + String.join("\n", newPerformanceLines)
                        + "\n\nCONFUSION MATRIX\n" + String.join("\n", newConfusionLines)
                        + "\n\nClick Detect Fraud, then Generate All Reports.";
            }

            @Override protected void done() {
                setCursor(Cursor.getDefaultCursor());
                try {
                    String output = get();
                    model = trainedModel;
                    testingData = testSet;
                    performanceLines = newPerformanceLines;
                    analysisLines = newAnalysisLines;
                    confusionLines = newConfusionLines;
                    datasetLines = newDatasetLines;
                    modelStatus.setText("Trained Successfully");
                    resultArea.setText(output);
                } catch (Exception ex) {
                    model = null;
                    testingData = null;
                    modelStatus.setText("Training Failed");
                    resultArea.setText("TRAINING FAILED\n\n" + rootMessage(ex));
                }
            }
        }.execute();
    }

    private String bar(int value, int total) {
        int length = total == 0 ? 0 : (int) Math.round(30.0 * value / total);
        return "[" + "#".repeat(length) + " ".repeat(Math.max(0, 30 - length)) + "] " + value;
    }

    private int countClass(Instances data, String value) {
        int index = data.classAttribute().indexOfValue(value);
        int count = 0;
        for (int i = 0; i < data.numInstances(); i++)
            if ((int) data.instance(i).classValue() == index) count++;
        return count;
    }

    private void detectFraud() {
        if (model == null || testingData == null) {
            JOptionPane.showMessageDialog(this, "Please upload the dataset and train the model first.");
            return;
        }
        resultArea.setText("Scanning the testing dataset...\nPlease wait.");
        setCursor(Cursor.getPredefinedCursor(Cursor.WAIT_CURSOR));
        new SwingWorker<String, Void>() {
            private int aTP, aFP, aTN, aFN;
            private List<String[]> rows = new ArrayList<>();
            @Override protected String doInBackground() throws Exception {
                int firstFlagged = -1;
                String firstPred = "", firstActual = "";
                for (int i = 0; i < testingData.numInstances(); i++) {
                    Instance row = testingData.instance(i);
                    int predictedIndex = (int) model.classifyInstance(row);
                    String predicted = testingData.classAttribute().value(predictedIndex);
                    String actual = testingData.classAttribute().value((int) row.classValue());
                    String result = predicted.equals(actual) ? "CORRECT" : "INCORRECT";
                    if (predicted.equals("1") && actual.equals("1")) aTP++;
                    else if (predicted.equals("1") && actual.equals("0")) aFP++;
                    else if (predicted.equals("0") && actual.equals("0")) aTN++;
                    else if (predicted.equals("0") && actual.equals("1")) aFN++;
                    if (predicted.equals("1")) {
                        rows.add(new String[]{String.valueOf(i + 1), "FRAUDULENT", actual, result});
                        if (firstFlagged < 0) { firstFlagged = i; firstPred = predicted; firstActual = actual; }
                    }
                }
                StringBuilder s = new StringBuilder("========== FRAUD DETECTION SUMMARY ==========\n\n");
                if (firstFlagged >= 0) {
                    s.append("First flagged test record: ").append(firstFlagged + 1).append("\n")
                     .append("Predicted: ").append(firstPred.equals("1") ? "FRAUDULENT" : "GENUINE").append("\n")
                     .append("Actual class: ").append(firstActual).append(" (0 = genuine, 1 = fraud)\n")
                     .append("Prediction: ").append(firstPred.equals(firstActual) ? "CORRECT" : "INCORRECT").append("\n\n");
                } else s.append("No transactions were predicted as fraud.\n\n");
                s.append("True Positives: ").append(aTP).append("\n")
                 .append("False Positives: ").append(aFP).append("\n")
                 .append("True Negatives: ").append(aTN).append("\n")
                 .append("False Negatives: ").append(aFN).append("\n\n")
                 .append("Fraud predictions: ").append(aTP + aFP).append("\n")
                 .append("Genuine predictions: ").append(aTN + aFN).append("\n\n")
                 .append("Note: Record number refers to its position in the testing subset, not the original CSV row number.");
                return s.toString();
            }
            @Override protected void done() {
                setCursor(Cursor.getDefaultCursor());
                try {
                    String text = get();
                    tp = aTP; fp = aFP; tn = aTN; fn = aFN;
                    fraudRows = rows;
                    detectionComplete = true;
                    resultArea.setText(text + "\n\nDetection completed successfully. You can now generate all reports.");
                } catch (Exception ex) {
                    resultArea.setText("DETECTION FAILED\n" + rootMessage(ex));
                }
            }
        }.execute();
    }

    private void generateReports() {
        if (model == null || testingData == null) {
            JOptionPane.showMessageDialog(this, "Please train the model before generating reports.");
            return;
        }
        if (!detectionComplete) {
            int choice = JOptionPane.showConfirmDialog(this,
                    "Fraud detection has not been run yet. Run it now and generate reports?",
                    "Run Detection", JOptionPane.YES_NO_OPTION);
            if (choice != JOptionPane.YES_OPTION) return;
            detectFraud();
            JOptionPane.showMessageDialog(this, "Detection is running. Click Generate All Reports again after it finishes.");
            return;
        }
        JFileChooser chooser = new JFileChooser();
        chooser.setDialogTitle("Choose folder for reports");
        chooser.setFileSelectionMode(JFileChooser.DIRECTORIES_ONLY);
        chooser.setAcceptAllFileFilterUsed(false);
        if (chooser.showSaveDialog(this) != JFileChooser.APPROVE_OPTION) return;
        File folder = chooser.getSelectedFile();
        try {
            writePdf(new File(folder, "01_Model_Performance_Report.pdf"), "MODEL PERFORMANCE REPORT", performanceLines);
            writePdf(new File(folder, "02_Transaction_Analysis_Report.pdf"), "TRANSACTION ANALYSIS REPORT", analysisLines);
            List<String> fraudLines = new ArrayList<>();
            fraudLines.add("Total transactions predicted as fraud: " + fraudRows.size());
            fraudLines.add("Correctly detected fraud (true positives): " + tp);
            fraudLines.add("False alarms (false positives): " + fp);
            fraudLines.add("");
            fraudLines.add("SECTION A - CORRECTLY DETECTED FRAUD TRANSACTIONS");
            fraudLines.add("Test record | Predicted result | Actual class | Result");
            for (String[] r : fraudRows) {
                if ("CORRECT".equals(r[3])) fraudLines.add(String.join(" | ", r));
            }
            fraudLines.add("");
            fraudLines.add("SECTION B - FALSE ALARMS (GENUINE TRANSACTIONS FLAGGED AS FRAUD)");
            fraudLines.add("Test record | Predicted result | Actual class | Result");
            for (String[] r : fraudRows) {
                if ("INCORRECT".equals(r[3])) fraudLines.add(String.join(" | ", r));
            }
            fraudLines.add("");
            fraudLines.add("Actual class 0 = genuine; actual class 1 = fraud.");
            fraudLines.add("Record numbers refer to positions in the testing subset, not original CSV row numbers.");
            writePdf(new File(folder, "03_Fraud_Detection_Report.pdf"), "FRAUD DETECTION REPORT", fraudLines);
            writePdf(new File(folder, "04_Confusion_Matrix_Report.pdf"), "CONFUSION MATRIX REPORT", confusionLines);
            writePdf(new File(folder, "05_Dataset_Summary_Report.pdf"), "DATASET SUMMARY REPORT", datasetLines);
            writeFraudCsv(new File(folder, "Fraud_Detection_Details.csv"));
            resultArea.setText("ALL REPORTS GENERATED SUCCESSFULLY\n\nSaved in:\n" + folder.getAbsolutePath()
                    + "\n\n1. Model Performance Report (PDF)\n2. Transaction Analysis Report (PDF)\n3. Fraud Detection Report (PDF)\n4. Confusion Matrix Report (PDF)\n5. Dataset Summary Report (PDF)\n6. Fraud Detection Details (CSV)\n\nYou can open the PDF files or the CSV file from the selected folder.");
            JOptionPane.showMessageDialog(this, "Five PDF reports and one CSV file were generated successfully.");
        } catch (Exception ex) {
            JOptionPane.showMessageDialog(this, "Could not generate reports: " + ex.getMessage());
        }
    }

    private void writeFraudCsv(File file) throws IOException {
        try (BufferedWriter w = Files.newBufferedWriter(file.toPath(), StandardCharsets.UTF_8)) {
            w.write("Category,Test Record Number,Predicted Result,Actual Class,Prediction Result\n");
            // Write true detections first, followed by false alarms, matching the PDF report.
            for (String[] r : fraudRows) {
                if ("CORRECT".equals(r[3])) {
                    w.write(csv("Correctly detected fraud") + "," + csv(r[0]) + "," + csv(r[1]) + "," + csv(r[2]) + "," + csv(r[3]) + "\n");
                }
            }
            for (String[] r : fraudRows) {
                if ("INCORRECT".equals(r[3])) {
                    w.write(csv("False alarm - genuine transaction") + "," + csv(r[0]) + "," + csv(r[1]) + "," + csv(r[2]) + "," + csv(r[3]) + "\n");
                }
            }
        }
    }

    private String csv(String value) { return "\"" + value.replace("\"", "\"\"") + "\""; }

    // Small built-in PDF writer: no additional PDF library is required.
    private void writePdf(File file, String title, List<String> lines) throws IOException {
        List<String> all = new ArrayList<>();
        all.add(title);
        all.add("Generated by Intelligent Credit Card Fraud Detection System");
        all.add(" ");
        all.addAll(lines);
        List<List<String>> pages = new ArrayList<>();
        for (int i = 0; i < all.size(); i += 48)
            pages.add(new ArrayList<>(all.subList(i, Math.min(i + 48, all.size()))));
        if (pages.isEmpty()) pages.add(Collections.singletonList(title));

        int pageCount = pages.size();
        int fontObj = 3;
        int firstPageObj = 4;
        int totalObjects = 3 + pageCount * 2;
        String[] objects = new String[totalObjects + 1];
        objects[1] = "<< /Type /Catalog /Pages 2 0 R >>";
        StringBuilder kids = new StringBuilder();
        for (int p = 0; p < pageCount; p++) kids.append(firstPageObj + p * 2).append(" 0 R ");
        objects[2] = "<< /Type /Pages /Kids [" + kids + "] /Count " + pageCount + " >>";
        objects[fontObj] = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>";
        for (int p = 0; p < pageCount; p++) {
            int pageObj = firstPageObj + p * 2;
            int contentObj = pageObj + 1;
            StringBuilder stream = new StringBuilder("BT\n/F1 10 Tf\n50 790 Td\n14 TL\n");
            for (String line : pages.get(p)) {
                String safe = pdfSafe(line);
                stream.append("(").append(pdfEscape(safe)).append(") Tj\nT*\n");
            }
            stream.append("ET");
            byte[] streamBytes = stream.toString().getBytes(StandardCharsets.US_ASCII);
            objects[pageObj] = "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << /Font << /F1 "
                    + fontObj + " 0 R >> >> /Contents " + contentObj + " 0 R >>";
            objects[contentObj] = "<< /Length " + streamBytes.length + " >>\nstream\n" + stream + "\nendstream";
        }
        try (OutputStream out = new PdfCountingOutputStream(new BufferedOutputStream(new FileOutputStream(file)))) {
            writeAscii(out, "%PDF-1.4\n");
            long[] offsets = new long[totalObjects + 1];
            for (int i = 1; i <= totalObjects; i++) {
                offsets[i] = countBytesSoFar(file, out);
                writeAscii(out, i + " 0 obj\n" + objects[i] + "\nendobj\n");
            }
            long xref = countBytesSoFar(file, out);
            writeAscii(out, "xref\n0 " + (totalObjects + 1) + "\n0000000000 65535 f \n");
            for (int i = 1; i <= totalObjects; i++) writeAscii(out, String.format(Locale.US, "%010d 00000 n \n", offsets[i]));
            writeAscii(out, "trailer\n<< /Size " + (totalObjects + 1) + " /Root 1 0 R >>\nstartxref\n" + xref + "\n%%EOF");
        }
    }

    // PDF offsets are calculated using the byte length of the exact ASCII prefix.
    private long countBytesSoFar(File ignored, OutputStream out) throws IOException {
        if (out instanceof PdfCountingOutputStream) return ((PdfCountingOutputStream) out).count;
        return 0;
    }

    private static class PdfCountingOutputStream extends FilterOutputStream {
        long count = 0;
        PdfCountingOutputStream(OutputStream out) { super(out); }
        @Override public void write(int b) throws IOException { out.write(b); count++; }
        @Override public void write(byte[] b, int off, int len) throws IOException { out.write(b, off, len); count += len; }
    }

    private void writeAscii(OutputStream out, String value) throws IOException {
        out.write(value.getBytes(StandardCharsets.US_ASCII));
    }
    private String pdfSafe(String s) {
        StringBuilder b = new StringBuilder();
        for (char c : s.toCharArray()) b.append(c >= 32 && c <= 126 ? c : '?');
        return b.toString();
    }
    private String pdfEscape(String s) { return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)"); }

    private String rootMessage(Exception ex) {
        Throwable t = ex;
        while (t.getCause() != null) t = t.getCause();
        return t.getMessage() == null ? t.toString() : t.getMessage();
    }

    public static void main(String[] args) {
        SwingUtilities.invokeLater(() -> new Main().setVisible(true));
    }
}
