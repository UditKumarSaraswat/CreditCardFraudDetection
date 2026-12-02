
import weka.classifiers.Evaluation;
import weka.classifiers.trees.RandomForest;
import weka.core.Instances;
import weka.core.converters.CSVLoader;
import weka.filters.Filter;
import weka.filters.unsupervised.attribute.NumericToNominal;

import java.io.File;
import java.util.Random;

public class FraudDetection {

    public static void main(String[] args) {

        try {
            // 1. Load CSV dataset
            File file = new File("dataset/creditcard.csv");

            if (!file.exists()) {
                System.out.println("Dataset not found!");
                return;
            }

            CSVLoader loader = new CSVLoader();
            loader.setSource(file);

            Instances data = loader.getDataSet();

            System.out.println("Dataset loaded successfully!");
            System.out.println("Total transactions: " + data.numInstances());

            // 2. Set target column (last column: Class)
            data.setClassIndex(data.numAttributes() - 1);

            // 3. Convert numeric Class column into nominal classes
            NumericToNominal converter = new NumericToNominal();
            converter.setAttributeIndices("last");
            converter.setInputFormat(data);

            data = Filter.useFilter(data, converter);
            data.setClassIndex(data.numAttributes() - 1);

            System.out.println("Data preprocessing completed!");

            // 4. Shuffle and split dataset into 80% training and 20% testing
            data.randomize(new Random(42));
            data.stratify(5);

            Instances trainingData = data.trainCV(5, 0);
            Instances testingData = data.testCV(5, 0);

            System.out.println("Training records: " +
                    trainingData.numInstances());

            System.out.println("Testing records: " +
                    testingData.numInstances());

            // 5. Create Random Forest model
            RandomForest randomForest = new RandomForest();

            randomForest.setNumIterations(50);
            randomForest.setSeed(42);

            System.out.println("\nTraining Random Forest model...");

            randomForest.buildClassifier(trainingData);

            System.out.println("Model trained successfully!");

            // 6. Evaluate model on unseen test data
            Evaluation evaluation = new Evaluation(trainingData);
            evaluation.evaluateModel(randomForest, testingData);

            // 7. Find fraud class index
            int fraudIndex =
                    testingData.classAttribute().indexOfValue("1");

            if (fraudIndex < 0) {
                throw new Exception("Fraud class '1' not found!");
            }

            // 8. Display performance metrics
            System.out.println("\n========== MODEL RESULTS ==========");

            System.out.printf("Accuracy: %.2f%%%n",
                    evaluation.pctCorrect());

            System.out.printf("Precision: %.4f%n",
                    evaluation.precision(fraudIndex));

            System.out.printf("Recall: %.4f%n",
                    evaluation.recall(fraudIndex));

            System.out.printf("F1 Score: %.4f%n",
                    evaluation.fMeasure(fraudIndex));

            System.out.println("\nConfusion Matrix:");

            double[][] matrix = evaluation.confusionMatrix();

            System.out.println("             Predicted");
            System.out.println("             Genuine  Fraud");

            for (int i = 0; i < matrix.length; i++) {
                System.out.printf("%-12s", 
                        testingData.classAttribute().value(i));

                for (int j = 0; j < matrix[i].length; j++) {
                    System.out.printf("%9.0f", matrix[i][j]);
                }

                System.out.println();
            }

            // 9. Display sample predictions
            System.out.println("\n========== SAMPLE PREDICTIONS ==========");

            for (int i = 0; i < Math.min(10, testingData.numInstances()); i++) {

                double actual = testingData.instance(i).classValue();

                double predicted =
                        randomForest.classifyInstance(testingData.instance(i));

                String actualLabel =
                        testingData.classAttribute().value((int) actual);

                String predictedLabel =
                        testingData.classAttribute().value((int) predicted);

                System.out.println(
                        "Transaction " + (i + 1) +
                        " | Actual: " + actualLabel +
                        " | Predicted: " + predictedLabel
                );
            }

            System.out.println("\nFraud detection completed!");

        } catch (Exception e) {

            System.out.println("Error: " + e.getMessage());
            e.printStackTrace();
        }
    }
}
