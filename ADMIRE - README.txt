AdMIRe - Advancing Multimodal Idiomaticity Representation

University of Sheffield, 2025


-------

CHANGE LOG:

 v2 (13 Aug 2025): Subtask A EN data (Train and Extended Evaluation) updated to correct an error in the item "pain in the neck";
 		    the literal and idiomatic sentences were exchanged in the original dataset, so the sense labels and expected
 		    image ordering were incorrect.
 		    
 		   Sample data added for convenience.

-------


The AdMIRe shared task was organised and run as SemEval-2025 Task 1: https://semeval.github.io/SemEval2025/

The datasets contain potentially idiomatic expressions (PIEs) in English (EN) and Brazilian Portuguese (PT), context sentences in which the expressions are used in either a literal or idiomatic sense and associated images depicting the expressions with either a single image or a sequence of three images capturing change over time (like a comic strip).

See the task website (https://semeval2025-task1.github.io/), the attached task description document (SemEval_2025_Task_1__ADMIRE___Advancing_Multimodal_Idiomaticity_Representation.pdf) or the following task paper for more information:

Thomas Pickard, Aline Villavicencio, Maggie Mi, Wei He, Dylan Phelps, Carolina Scarton and Marco Idiart. 2025. SemEval-2025 Task 1: AdMIRe - Advancing Multimodal Idiomaticity Representation. 
Proceedings of the 19th International Workshop on Semantic Evaluations (SemEval-2025). Association for Computational Linguistics, Vienna, Austria.


-------

Data description:

The AdMIRe task consists of two independent subtasks, with differing objectives and data structures.

 -----
 Subtask A

 For each PIE, the task is to rank the 5 images according to how well they represent the meaning of the target expression as it is used in the context sentence.

 Each of the data segments contains a multiple subfolders (one per expression) containing the image files, and a tab-separated .tsv file with the following columns:

	compound	  The potentially idiomatic noun compound to which the other data relates. This compound will appear (once) within sentence.
	subset		  Indicates the data subset to which the item belongs. Values: {Train, Sample, Dev, Test, Extended Evaluation}.
	sentence_type	I  ndicates which sense of compound is used in sentence. Values: {idiomatic, literal}. 
	This field will is included in this version of the data but should not be consumed by participating systems. It is provided for information and analysis purposes, and as a possible target for system component training.
	sentence	  Target sentence in which compound appears.
	expected_order	  List of image names. This is the target output for the shared task which will be used for evaluation. This field will is included in this version of the data but should not be consumed by participating systems.
	image{n}_name	  Filename of the nth candidate image. This file is located in the subfolder which shares its name with compound, e.g. “green fingers/10027562830.png”.
	image{n}_caption  Machine-generated descriptive caption of the nth candidate image. This is intended for participants who do not wish to perform image processing, but may be used to supplement the image files if desired. Note that the descriptions may not accurately reflect the intended content of the image, as they are the output of automatic captioning.	

Note: {n} for image name and caption ranges from 1 to 5 inclusive.
Image name and caption fields are ordered by the (randomised) image filename.

There is one subfolder for each target compound. Each subfolder contains 5 image files, corresponding to the entries in image1_name to image5_name.


 The following data segments are provided:

  English (EN):
	AdMIRe Subtask A Train.zip				Training data				70 items
	AdMIRe Subtask A Dev (Labelled).zip			Development (model selection) data	15 items
	AdMIRe Subtask A Test (Labelled).zip			Test data				15 items
	AdMIRe Subtask A Extended Evaluation (Labelled).zip	Extended evaluation data		100 items

  Brazilian Portuguese (PT):
	AdMIRe Subtask A PT Train.zip				Training data				32 items
	AdMIRe Subtask A PT Dev (Labelled).zip			Development (model selection) data	10 items
	AdMIRe Subtask A PT Test (Labelled).zip			Test data				13 items
	AdMIRe Subtask A PT Extended Evaluation (Labelled).zip	Extended evaluation data		55 items

The Extended Evaluation datasets contain the same PIEs as the training, development and test sets but with different context sentences and image names.


 -----
 Subtask B

 For each PIE, the task is to select the candidate image which best completes the sequence of three images representing either the literal or idiomatic meaning of the target expression. The sense type label (idiomatic/literal) is also to be deduced.

 Each of the data segments contains a multiple subfolders (one per expression) containing the image files, and a tab-separated .tsv file with the following columns:

	compound		The potentially idiomatic noun compound to which the other data relates.
	subset			Indicates the data subset to which the item belongs. Values: {Train, Sample, Dev, Test, Extended Evaluation}.
	sentence_type		Indicates which sense of compound is represented by the image sequence to be completed. Values: {idiomatic, literal}. This is the secondary target output for the shared task and will be used for evaluation. This field was not included in the task dev and test datasets, but is provided here for analysis.
	expected_item		Filename of the candidate image which completes the image sequence. This is the primary target output for Subtask B and will be used for evaluation. This field was not included in the task dev and test datasets, but is provided here for analysis.
	sequence_caption1	Machine-generated descriptive caption of the first sequence image, s1.png. This is intended for participants who do not wish to perform image processing, but may be used to supplement the image files if desired. Note that the descriptions may not accurately reflect the intended content of the image, as they are the output of automatic captioning.	
	sequence_caption2	Machine-generated descriptive caption of the second sequence image s2.png.
	image{n}_name		Filename of the nth candidate image. This file is located in the subfolder which shares its name with compound, e.g. “guinea pig/39992220482.png”.
	image{n}_caption	Machine-generated descriptive caption of the nth candidate image. This is intended for participants who do not wish to perform image processing, but may be used to supplement the image files if desired. Note that the descriptions may not accurately reflect the intended content of the image, as they are the output of automatic captioning.	

Note: {n} for candidate image name and caption ranges from 1 to 4 inclusive.
Candidate image name and caption fields are ordered by the (randomised) image filename.

There is one subfolder for each target compound. Each subfolder contains 6 image files. s1.png and s2.png are the first and second sequence images, respectively. The other 4 image files are the candidates for completion of the sequence, and correspond to the entries in image1_name to image4_name.


 The following data segments are provided:

  English (EN):
	AdMIRe Subtask B Train.zip				Training data				20 items
	AdMIRe Subtask B Dev (Labelled).zip			Development (model selection) data	5 items
	AdMIRe Subtask B Test (Labelled).zip			Test data				5 items
	AdMIRe Subtask B Extended Evaluation (Labelled).zip	Extended evaluation data		30 items

The Extended Evaluation datasets contain the same PIEs as the training, development and test sets but with different context sentences and image names.
